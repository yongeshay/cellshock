"""Ingest: build data/autoloop/queue.json from the niche reports, then fetch media + subtitles + comments + metadata per video.

  queue.json     [{"hash","url","platform","niche","source":"sample"|"listing","tag","extra":{"item","video_url","comments"}|absent}]   (only items still to do)
  videos/<h>.json  the full record (see fetch_record); an existing file with fetch_error null/absent means "done" and the URL is never queued again
  media/<h>.mp4, media/<h>.*.vtt   git-ignored
  coverage.json  {platform: {"queued","attempted","ok","failed","skipped","cap_hit","reasons":{reason: n},"status","already_fetched"}}

Rules: P.wait(platform) before every network call; Ledger.note_fetch(platform) before every media download (False -> stop the platform, reason "cap");
a failing platform is marked blocked/degraded and the others continue; an item is retried at most once (never when the failure is a block). Nothing here raises for platform trouble."""
import argparse, glob, hashlib, json, os, re, subprocess, sys, time, urllib.error, urllib.parse, urllib.request

from engine.autoloop import budget as B, platforms as P

ROOT = B.ROOT
OUT_DIR = os.path.join(ROOT, "data", "autoloop")
PLATFORMS = ("youtube", "tiktok", "instagram")
MAX_SECONDS, MAX_COMMENTS, MAX_BYTES = 90, 50, 150 * 1024 * 1024
META_TIMEOUT, DL_TIMEOUT = 120, 300
APIFY_INGEST_MAX = 8   # paid Apify results per niche per platform (TikTok listings; also the wanted number of Instagram videos)
APIFY_INGEST_CAP = {"tiktok": 8, "instagram": 12}   # paid rows per niche per platform; Instagram needs spare rows because image/carousel rows are dropped
APIFY_PLATFORMS = ("tiktok", "instagram")
BLOCK_REASONS = ("bot_check", "login_wall", "http_403", "rate_limited", "ytdlp_missing")
BLOCK_STOP_AFTER = 3   # consecutive blocked failures with no success -> stop the platform for this run
YT_FORMAT = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]/b"


# ---------- canonical URLs
def canonical_url(url):
    """Same video -> same string: YouTube watch/shorts/youtu.be -> https://www.youtube.com/shorts/ID, TikTok -> https://www.tiktok.com/@user/video/ID,
    Instagram p/reel/reels/tv -> https://www.instagram.com/reel/CODE/; anything else: lowercase host, no query/fragment."""
    u = str(url or "").strip()
    if not u: return ""
    if "://" not in u: u = "https://" + u
    p = urllib.parse.urlsplit(u)
    host, path = (p.hostname or "").lower(), p.path or ""
    bare = host[4:] if host.startswith("www.") else host
    segs = [s for s in path.split("/") if s]
    if bare in ("youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"):
        vid = None
        if bare == "youtu.be" and segs: vid = segs[0]
        elif segs and segs[0] in ("shorts", "embed", "live", "v") and len(segs) > 1: vid = segs[1]
        elif segs and segs[0] == "watch": vid = (urllib.parse.parse_qs(p.query).get("v") or [None])[0]
        if vid: return f"https://www.youtube.com/shorts/{vid}"
    if bare == "tiktok.com" and len(segs) >= 3 and segs[0].startswith("@") and segs[1] == "video":
        return f"https://www.tiktok.com/{segs[0].lower()}/video/{segs[2]}"
    if bare == "instagram.com":
        for i, s in enumerate(segs):
            if s in ("p", "reel", "reels", "tv") and i + 1 < len(segs): return f"https://www.instagram.com/reel/{segs[i + 1]}/"
    return f"https://{host}{path.rstrip('/')}" if p.scheme else u


def url_hash(url): return hashlib.sha1(canonical_url(url).encode()).hexdigest()


def platform_of(url):
    h = (urllib.parse.urlsplit(canonical_url(url)).hostname or "")
    return "youtube" if "youtube" in h else "tiktok" if "tiktok" in h else "instagram" if "instagram" in h else None


# ---------- small io helpers
def _load(path, default):
    try:
        with open(path) as fh: return json.load(fh)
    except (OSError, ValueError): return default


def _dump(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh: json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _log(msg): print(msg, file=sys.stderr)


def classify(err):
    """Failure text -> (reason key, blocking?). Blocking = the platform itself refuses us (not one bad video)."""
    e = str(err or "").lower()
    if "not a bot" in e or "confirm you" in e and "bot" in e or "captcha" in e: return "bot_check", True
    if "login" in e or "log in" in e or "sign in" in e or "cookies" in e or "authentication" in e: return "login_wall", True
    if "403" in e or "forbidden" in e: return "http_403", True
    if "429" in e or "too many requests" in e or "rate limit" in e: return "rate_limited", True
    if "timed out" in e or "timeout" in e: return "timeout", False
    if "private" in e or "unavailable" in e or "removed" in e or "404" in e or "not found" in e: return "unavailable", False
    if "could not run" in e: return "ytdlp_missing", True
    return "extractor_error", False


# ---------- queue
class Ingest:
    def __init__(self, out_dir=None, ledger=None):
        self.out = out_dir or OUT_DIR
        self.ledger = ledger or B.Ledger(os.path.join(self.out, "ledger.json"))
        self.videos, self.media = os.path.join(self.out, "videos"), os.path.join(self.out, "media")
        self.cov = {}
        self.list_reasons = {}   # platform -> [listing failure reasons]
        self.apify_capped = set()   # platforms whose Apify listing was stopped by the APIFY_MAX_USD cap
        self.list_blocks = {}       # platform -> consecutive blocked listing failures (no success in between)
        self.list_stopped = set()   # platforms whose listing stopped after BLOCK_STOP_AFTER consecutive blocks
        self._last_fetched = None   # paid rows of the last Instagram listing (before the non-video filter)

    def _rel(self, path):
        return os.path.relpath(path, ROOT) if os.path.abspath(path).startswith(ROOT + os.sep) else path

    def is_done(self, h):
        d = _load(os.path.join(self.videos, h + ".json"), None)
        return isinstance(d, dict) and not d.get("fetch_error")

    def chosen_niches(self, names=None):
        reports = []
        doc = _load(os.path.join(self.out, "niches.json"), {})
        for r in doc.get("niches") or []:
            if isinstance(r, dict): reports.append(r)
        if names:
            want = [P_slug(n) for n in names]
            by = {r.get("slug"): r for r in reports}
            out = []
            for w in want:
                r = by.get(w) or _load(os.path.join(self.out, "niches", w + ".json"), None)
                if isinstance(r, dict): out.append(r)
                else: _log(f"ingest: niche '{w}' not found")
            return out
        return reports[:3]

    def build_queue(self, niches, per_platform=5, platforms=PLATFORMS):
        """Samples first, then listings per niche hashtag, until per_platform URLs per (niche, platform); dedupes by hash across niches; drops done hashes.
        With APIFY_TOKEN, TikTok/Instagram listings are capped at APIFY_INGEST_MAX (8) paid results per niche per platform and by the ledger's apify_usd cap."""
        with P.apify_session(self.ledger):
            queue = self._build_queue(niches, per_platform, platforms)
            self._apify_cov(P.apify_stats())
        _dump(os.path.join(self.out, "coverage.json"), self.cov)
        return queue

    def _apify_cov(self, stats):
        for p, actor in (("tiktok", P.TIKTOK_ACTOR), ("instagram", P.APIFY_ACTOR)):
            if p not in self.cov: continue
            a, c = stats["by_actor"].get(actor) or {"results": 0, "usd": 0.0}, self.cov[p].setdefault("apify", {"results": 0, "usd": 0.0, "cap_hit": False})
            c["results"] += a["results"]; c["usd"] = round(c["usd"] + a["usd"], 6); c["cap_hit"] = c["cap_hit"] or p in self.apify_capped

    def _build_queue(self, niches, per_platform, platforms):
        queue, seen = [], {}
        self.cov = {p: self._blank() for p in platforms}
        for rep in niches:
            slug = rep.get("slug") or P_slug(rep.get("name"))
            count = {p: 0 for p in platforms}
            apify_left = {p: APIFY_INGEST_CAP[p] for p in APIFY_PLATFORMS} if P.apify_enabled() else {}
            want = {p: max(per_platform, APIFY_INGEST_MAX) if p in apify_left else per_platform for p in platforms}   # Apify platforms: up to 8 per niche
            def add(p, url, source, tag=None, extra=None):
                url = canonical_url(url)
                if not url or p not in platforms: return False
                h = url_hash(url)
                if h in seen:
                    e = seen[h]
                    if extra and not e.get("extra"): e["extra"] = extra   # a later listing carried the media URL
                    return False
                if count[p] >= want[p]: return False
                if self.is_done(h): seen[h] = {}; count[p] += 1; self.cov[p]["already_fetched"] += 1; return False
                e = {"hash": h, "url": url, "platform": p, "niche": slug, "source": source, "tag": tag}
                if extra: e["extra"] = extra
                seen[h] = e; queue.append(e); count[p] += 1
                return True
            for s in rep.get("samples") or []:
                p = s.get("platform") or platform_of(s.get("url"))
                if p in platforms and s.get("url"): add(p, s["url"], "sample")
            for p in platforms:
                missing = lambda: any(e["platform"] == p and e["niche"] == slug and not e.get("extra") for e in queue) if p == "instagram" else False
                for tag in rep.get("hashtags") or []:
                    if count[p] >= want[p] and not missing(): break
                    if p in self.list_stopped: break
                    n = want[p]
                    if p in apify_left:
                        if apify_left[p] <= 0 or p in self.apify_capped: break
                        n = min(want[p], apify_left[p])
                    self._last_fetched = None
                    got = self._list(p, tag, n)
                    if p in apify_left: apify_left[p] -= (self._last_fetched if self._last_fetched is not None else len(got))
                    for url, extra in got:
                        add(p, url, "listing", tag, extra)
        for e in queue: self.cov[e["platform"]]["queued"] += 1
        _dump(os.path.join(self.out, "queue.json"), queue)
        return queue

    def _list(self, platform, tag, n):
        """-> [(url, extra|None)]; failure reasons are kept for the coverage report. Never raises. A platform whose listing is blocked BLOCK_STOP_AFTER times in a row
        (no success in between) is not listed again this run."""
        try:
            if platform == "youtube": items, st = P.youtube_shorts(tag, n)
            elif platform == "tiktok": items, st = P.tiktok_tag(tag, n)
            else:
                rows, st = P.instagram_media(tag, n)
                self._last_fetched = st.get("fetched")
                if st.get("dropped_non_video"):
                    c = self.cov[platform]; c["dropped_non_video"] = c.get("dropped_non_video", 0) + st["dropped_non_video"]
                self._track_blocks(platform, st)
                if st.get("cap"): self.apify_capped.add(platform)
                if not st.get("ok"): self.list_reasons.setdefault(platform, []).append(f"listing #{tag}: {st.get('reason')}")
                return [(r["item"].get("url"), {"item": r["item"], "video_url": r.get("video_url"), "comments": r.get("comments") or []}) for r in rows if r.get("item")]
        except Exception as e:
            items, st = [], {"ok": False, "reason": f"unexpected error: {str(e)[:200]}"}
        self._track_blocks(platform, st)
        if st.get("cap"): self.apify_capped.add(platform)
        if not st.get("ok"): self.list_reasons.setdefault(platform, []).append(f"listing #{tag}: {st.get('reason')}")
        return [(i.get("url"), {"item": i, "comments": []} if i.get("source") == "apify" else None) for i in items or []]

    def _track_blocks(self, platform, st):
        if st.get("ok"): self.list_blocks[platform] = 0; return
        if st.get("cap") or not classify(st.get("reason"))[1]: return
        self.list_blocks[platform] = self.list_blocks.get(platform, 0) + 1
        if self.list_blocks[platform] >= BLOCK_STOP_AFTER and platform not in self.list_stopped:
            self.list_stopped.add(platform)
            self.list_reasons.setdefault(platform, []).append(f"listing stopped after {BLOCK_STOP_AFTER} consecutive blocks")
            _log(f"ingest: {platform} listing blocked {BLOCK_STOP_AFTER} times in a row; not listing it again this run")

    @staticmethod
    def _blank(): return {"queued": 0, "attempted": 0, "ok": 0, "failed": 0, "skipped": 0, "cap_hit": False, "reasons": {}, "status": "ok", "already_fetched": 0, "apify": {"results": 0, "usd": 0.0, "cap_hit": False}}

    def _count(self, p, reason, key="failed"):
        c = self.cov[p]; c[key] += 1; c["reasons"][reason] = c["reasons"].get(reason, 0) + 1

    # ---------- fetching
    def run(self, queue=None, platforms=PLATFORMS):
        queue = queue if queue is not None else _load(os.path.join(self.out, "queue.json"), [])
        for p in platforms: self.cov.setdefault(p, self._blank())["queued"] = sum(1 for e in queue if e["platform"] == p)
        pending = {p: [e for e in queue if e["platform"] == p] for p in platforms}
        state = {p: {"stopped": None, "blocked_streak": 0} for p in platforms}
        if pending.get("instagram") and not self._ig_possible(pending["instagram"]):
            self._unsupported(pending["instagram"]); pending["instagram"] = []; state["instagram"]["stopped"] = "unsupported"
        while any(pending[p] for p in platforms):          # round robin so a global cap does not starve a platform
            for p in platforms:
                if not pending[p]: continue
                e = pending[p].pop(0)
                if state[p]["stopped"]:
                    s = state[p]["stopped"]; self._count(p, s if s in ("cap", "unsupported") else "not_attempted_after_" + s, "skipped"); continue
                try: self._fetch_one(e, state[p])
                except Exception as ex:   # last resort: one bad item never aborts the run
                    self._count(p, "unexpected_error"); self.cov[p]["attempted"] += 1; _log(f"ingest: {e['url']}: unexpected {ex!r}")
        for p in platforms: self._finish(p)
        _dump(os.path.join(self.out, "coverage.json"), self.cov)
        return self.cov

    def _ig_possible(self, entries):
        return bool(os.environ.get("APIFY_TOKEN")) or any((e.get("extra") or {}).get("video_url") for e in entries)

    def _unsupported(self, entries):
        c = self.cov["instagram"]
        for _ in entries: self._count("instagram", "no_video_source", "skipped")
        c["status"] = "unsupported"
        _log("ingest: instagram unsupported this run (no APIFY_TOKEN and the public endpoint carried no video_url)")

    def _finish(self, p):
        c = self.cov[p]
        if c["status"] == "unsupported": return
        listing = self.list_reasons.get(p) or []
        for r in listing[:3]: c["reasons"][r[:120]] = c["reasons"].get(r[:120], 0) + 1
        if c["attempted"] == 0 and c["queued"] == 0 and p in self.apify_capped: c["status"] = "cap"
        elif c["attempted"] == 0 and c["queued"] == 0: c["status"] = "blocked" if listing else "ok"
        elif c["attempted"] and c["ok"] == 0: c["status"] = "blocked" if any(r in BLOCK_REASONS for r in c["reasons"]) else "degraded"
        elif c["failed"] or listing: c["status"] = "degraded"
        else: c["status"] = "ok"

    def _fetch_one(self, e, st):
        p, h = e["platform"], e["hash"]
        if self.is_done(h): self._count(p, "already_fetched", "skipped"); return
        res = self._instagram(e) if p == "instagram" else self._ytdlp(e)
        kind = res[0]
        if kind == "skip": self._count(p, res[1], "skipped"); _log(f"ingest: skip {e['url']} ({res[1]})"); return
        if kind == "cap":
            c = self.cov[p]; c["cap_hit"] = True; st["stopped"] = "cap"; self._count(p, "cap", "skipped"); _log(f"ingest: cap reached for {p}; stopping it"); return
        self.cov[p]["attempted"] += 1
        if kind == "ok": self.cov[p]["ok"] += 1; st["blocked_streak"] = 0; return
        _, reason, blocking = res
        self._count(p, reason); _log(f"ingest: {p} {e['url']}: {reason}")
        if blocking and self.cov[p]["ok"] == 0:
            st["blocked_streak"] += 1
            if st["blocked_streak"] >= BLOCK_STOP_AFTER: st["stopped"] = reason; _log(f"ingest: {p} blocked ({reason}); skipping the rest")
        else: st["blocked_streak"] = 0

    # ---------- yt-dlp (youtube, tiktok)
    def _ytdlp_meta(self, e):
        args = ["-J", "--skip-download", "--no-warnings", "--no-playlist", "--write-comments"]
        if e["platform"] == "youtube": args += ["--extractor-args", f"youtube:max_comments={MAX_COMMENTS},all,0,0;comment_sort=top"]
        P.wait(e["platform"])
        info, err = P._run_json(args + [e["url"]], META_TIMEOUT)
        if err is None and not isinstance(info, dict): err = "yt-dlp returned no JSON"
        return info, err

    def _ytdlp(self, e):
        p, h = e["platform"], e["hash"]
        listed = (e.get("extra") or {}).get("item") if p == "tiktok" else None
        if listed: info, item, comments = {}, listed, []   # Apify listing carried the metadata: only the single video URL is requested from yt-dlp
        else:
            info, err = self._ytdlp_meta(e)
            if err and not classify(err)[1]: info, err = self._ytdlp_meta(e)     # one retry, never for a block
            if err: r, b = classify(err); return ("fail", r, b)
            item, comments = P.normalise_ytdlp(p, info), self._comments(info.get("comments"))
        dur = item.get("duration")
        if isinstance(dur, (int, float)) and dur > MAX_SECONDS: return ("skip", "too_long")
        if not self.ledger.note_fetch(p): return ("cap",)
        os.makedirs(self.media, exist_ok=True)
        out_tpl = os.path.join(self.media, h + ".%(ext)s")
        cmd = P._ytdlp_cmd() + ["--no-playlist", "--no-warnings", "-f", YT_FORMAT, "--merge-output-format", "mp4", "--write-subs", "--write-auto-subs",
                                "--sub-langs", "en.*,en", "--sub-format", "vtt", "--match-filter", f"duration<={MAX_SECONDS}", "-o", out_tpl, e["url"]]
        derr = None
        for attempt in (1, 2):
            P.wait(p)
            derr = self._run_download(cmd)
            if not derr and os.path.exists(os.path.join(self.media, h + ".mp4")): derr = None; break
            derr = derr or "yt-dlp produced no media file"
            if classify(derr)[1]: break
        mp4 = os.path.join(self.media, h + ".mp4")
        if listed and not os.path.exists(mp4) and derr: self._tiktok_apify_video(e, mp4)   # default off; media existence decides (APIFY_TIKTOK_VIDEOS=1)
        rec = self._record(e, item, comments)
        rec["media"] = self._rel(mp4) if os.path.exists(mp4) else None
        rec["subs"] = self._subs(h)
        if rec["media"] is None:
            r, b = classify(derr); rec["fetch_error"] = derr[:300]
            self._write(rec); return ("fail", r, b)
        self._write(rec); return ("ok",)

    def _tiktok_apify_video(self, e, path):
        """Opt-in (env APIFY_TIKTOK_VIDEOS=1) paid fallback after yt-dlp failed on the single webVideoUrl: Apify downloads that one video if the cap allows.
        -> None when the media was saved, else a failure reason (None-returning is the only success; callers keep the yt-dlp error otherwise)."""
        if os.environ.get("APIFY_TIKTOK_VIDEOS") != "1" or not P.apify_enabled(): return None
        price = P.apify_price(P.TIKTOK_ACTOR) + P.APIFY_TIKTOK_VIDEO_EXTRA
        with P.apify_session(self.ledger):
            rows, err, capped = P.apify_run(P.TIKTOK_ACTOR, {"postURLs": [e["url"]], "resultsPerPage": 1, "shouldDownloadVideos": True, "shouldDownloadCovers": False,
                                                              "shouldDownloadSubtitles": False}, 1, price)
            self._apify_cov(P.apify_stats())
        if capped: self.apify_capped.add("tiktok")
        if err or not rows: return err or "apify: no video row"
        r = rows[0]; vm = r.get("videoMeta") or {}
        url = next((u for u in (r.get("mediaUrls") or []) if u), None) or vm.get("downloadAddr")
        if not url: return "apify: no media url in the row"
        return self._download(url, path)

    @staticmethod
    def _run_download(cmd):
        try: pr = subprocess.run(cmd, capture_output=True, text=True, timeout=DL_TIMEOUT)
        except subprocess.TimeoutExpired: return f"yt-dlp timed out after {DL_TIMEOUT} s"
        except (OSError, ValueError) as ex: return f"yt-dlp could not run: {str(ex)[:200]}"
        if pr.returncode != 0: return "yt-dlp failed: " + ((pr.stderr or "").strip().splitlines() or ["no output"])[-1][:300]
        return None

    def _subs(self, h):
        files = sorted(glob.glob(os.path.join(glob.escape(self.media), h + ".*.vtt")))
        if not files: return None
        en = [f for f in files if re.search(r"\.en[^.]*\.vtt$", f)]
        return self._rel((en or files)[0])

    @staticmethod
    def _comments(raw):
        out = []
        for c in raw or []:
            if not isinstance(c, dict) or not (c.get("text") or "").strip(): continue
            likes = c.get("like_count") if c.get("like_count") is not None else c.get("likes")
            out.append({"text": c["text"], "likes": int(likes or 0), "author": c.get("author") or c.get("author_id")})
        out.sort(key=lambda c: c["likes"], reverse=True)
        return out[:MAX_COMMENTS]

    # ---------- instagram
    def _instagram(self, e):
        x = e.get("extra") or {}
        item, vurl = x.get("item"), x.get("video_url")
        if not vurl: return ("fail", "no_video_url", False)
        dur = (item or {}).get("duration")
        if isinstance(dur, (int, float)) and dur > MAX_SECONDS: return ("skip", "too_long")
        if not self.ledger.note_fetch("instagram"): return ("cap",)
        os.makedirs(self.media, exist_ok=True)
        path = os.path.join(self.media, e["hash"] + ".mp4")
        err = None
        for attempt in (1, 2):
            P.wait("instagram")
            err = self._download(vurl, path)
            if not err: break
            if classify(err)[1]: break
        rec = self._record(e, item or {"id": e["url"]}, self._comments(x.get("comments")))
        rec["media"] = self._rel(path) if not err else None
        if err:
            rec["fetch_error"] = err[:300]; self._write(rec)
            r, b = classify(err); return ("fail", r, b)
        self._write(rec); return ("ok",)

    @staticmethod
    def _download(url, path):
        req = urllib.request.Request(url, headers={"User-Agent": P.BROWSER_UA})
        tmp, size = path + ".part", 0
        try:
            with urllib.request.urlopen(req, timeout=P.HTTP_TIMEOUT) as r, open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    size += len(chunk)
                    if size > MAX_BYTES: raise OSError("file too large")
                    fh.write(chunk)
            if size == 0: raise OSError("empty download")
            os.replace(tmp, path); return None
        except urllib.error.HTTPError as ex: err = f"HTTP {ex.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as ex: err = f"network error: {str(getattr(ex, 'reason', ex))[:200]}"
        try: os.remove(tmp)
        except OSError: pass
        return err

    # ---------- records
    def _record(self, e, item, comments):
        return {"hash": e["hash"], "url": e["url"], "platform": e["platform"], "id": str(item.get("id")), "niche": e.get("niche"),
                "title": item.get("title"), "description": item.get("description") or item.get("title"), "uploader": item.get("uploader"),
                "uploader_id": item.get("uploader_id"), "followers": item.get("followers"), "views": item.get("views"), "likes": item.get("likes"),
                "comments_count": item.get("comments_count"), "upload_ts": item.get("upload_ts"), "duration": item.get("duration"),
                "width": item.get("width"), "height": item.get("height"), "tags": item.get("tags") or [], "music": item.get("music"),
                "media": None, "subs": None, "comments": comments, "fetched_at": int(time.time()), "fetch_error": None}

    def _write(self, rec): _dump(os.path.join(self.videos, rec["hash"] + ".json"), rec)


def P_slug(s): return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "niche"


def table(cov):
    cols = ("queued", "attempted", "ok", "failed", "skipped")
    lines = [f"{'platform':<10} " + " ".join(f"{c:>9}" for c in cols) + "  cap  status       reasons"]
    for p, c in cov.items():
        lines.append(f"{p:<10} " + " ".join(f"{c[k]:>9}" for k in cols) + f"  {'yes' if c['cap_hit'] else 'no ':<3}  {c['status']:<11}  " +
                     "; ".join(f"{k} x{v}" for k, v in c["reasons"].items()))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Queue and fetch videos (media, subs, comments, metadata) for the chosen niches")
    ap.add_argument("--niches", help="comma separated niche slugs/names (default: the top 3 ranked in data/autoloop/niches.json)")
    ap.add_argument("--per-platform", type=int, default=8)
    ap.add_argument("--platforms", default=",".join(PLATFORMS))
    a = ap.parse_args(argv)
    plats = tuple(p for p in (x.strip() for x in a.platforms.split(",")) if p in PLATFORMS) or PLATFORMS
    ing = Ingest()
    niches = ing.chosen_niches([n.strip() for n in a.niches.split(",") if n.strip()] if a.niches else None)
    if not niches: _log("ingest: no niches found (run engine.autoloop.niches first)")
    queue = ing.build_queue(niches, max(1, a.per_platform), plats)
    cov = ing.run(queue, plats)
    print(table(cov))
    return 0


if __name__ == "__main__":
    sys.exit(main())
