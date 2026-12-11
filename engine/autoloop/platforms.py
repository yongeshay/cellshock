"""Metadata listings (never media downloads) for YouTube Shorts, TikTok and Instagram, and the Play Store category scan.

Every listing helper returns (items, status):
  items   [normalised item]   {"platform","id","url","title","uploader","uploader_id","followers","views","likes","comments_count",
                               "upload_ts","duration","width","height","tags","music":{"id","title","artist"}|None}
  status  {"platform","ok","reason","count"}   ok False carries the reason; a failing platform never raises (the loop just records why).
The Instagram status also carries "related_tags" (a list, possibly empty) when the endpoint gave them.

All network work (yt-dlp subprocesses, urllib) has a timeout and a per-platform rate limiter (min seconds between calls, default 2 s) that ingest shares via `wait(platform)`."""
import contextlib, datetime, json, os, re, shutil, tempfile, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request

from engine.autoloop import budget as B

LIST_TIMEOUT, META_TIMEOUT, HTTP_TIMEOUT = 90, 60, 45
APIFY_ACTOR = "apify~instagram-hashtag-scraper"   # the "apify/instagram-hashtag-scraper" actor, as the API path spells it
TIKTOK_ACTOR = "clockworks~tiktok-scraper"
# Estimated USD per result (pay-per-result pricing). TikTok is listed at $0.0017 but we assume $0.003 (free plan) so the estimate is never low.
APIFY_PRICE = {TIKTOK_ACTOR: 0.003, APIFY_ACTOR: 0.0026}
APIFY_TIKTOK_VIDEO_EXTRA = 0.003   # assumed extra per result when the actor also downloads videos (APIFY_TIKTOK_VIDEOS=1 only)
APIFY_TIMEOUT = 120
APIFY_MIN_CHARGE_USD = 0.50   # Apify rejects maxTotalChargeUsd below its per-actor minimum; real spend stays limited by maxItems and our ledger check
IG_APIFY_MAX = 12             # most paid Instagram rows requested per niche listing (we ask for 2x the wanted count, within this)
IG_APP_ID = "936619743392459"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


# ---------- per-platform rate limiter
class RateLimiter:
    """wait(platform) sleeps so that two calls on one platform are at least min_interval seconds apart. Thread-safe; clock/sleep are injectable for tests."""
    def __init__(self, min_interval=2.0, clock=time.monotonic, sleep=time.sleep):
        self.default, self.clock, self.sleep = float(min_interval), clock, sleep
        self.intervals, self._last, self._lock = {}, {}, threading.Lock()

    def set_interval(self, platform, seconds): self.intervals[platform] = float(seconds)

    def wait(self, platform):
        """Blocks until this platform may be called again; returns the seconds slept."""
        with self._lock:
            gap = self.intervals.get(platform, self.default)
            last = self._last.get(platform)
            slept = 0.0
            if last is not None:
                slept = max(0.0, gap - (self.clock() - last))
                if slept > 0: self.sleep(slept)
            self._last[platform] = self.clock()
            return slept


limiter = RateLimiter()
def wait(platform): return limiter.wait(platform)


# ---------- diagnostics: stderr/body tails, token-scrubbed
_SECRET_RE = re.compile(r"(?i)\b(token|api[_-]?key|key|secret|password|sessionid|authorization|cookie|access_token)\b([\"'\s:=]+)(?:bearer\s+)?([^\s\"'&,;]+)")
_ENV_SECRETS = ("APIFY_TOKEN", "ANTHROPIC_API_KEY", "GITHUB_TOKEN", "GH_TOKEN")


def scrub(text):
    """Removes anything token-like (token=..., Bearer ..., apify_api_..., values of known secret env vars) from diagnostics text."""
    t = str(text or "")
    for name in _ENV_SECRETS:
        v = os.environ.get(name)
        if v and len(v) >= 6: t = t.replace(v, "***")
    t = re.sub(r"(?i)bearer\s+[\w.~+/=-]+", "Bearer ***", t)
    t = re.sub(r"apify_api_\w+", "***", t)
    return _SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}***", t)


def tail(text, n=200):
    """Last n chars of the scrubbed text, whitespace flattened."""
    return re.sub(r"\s+", " ", scrub(text)).strip()[-n:]


def _log_fail(label, text):
    t = tail(text)
    if t: print(f"[autoloop] {label} failed: {t}", file=sys.stderr)
    return t


def _status(platform, ok, reason=None, count=0): return {"platform": platform, "ok": bool(ok), "reason": reason, "count": int(count)}


# ---------- normalisation
def _int(v):
    try: return int(v) if v is not None and v is not False else None
    except (TypeError, ValueError): return None


def _ts(info):
    t = _int(info.get("timestamp") or info.get("release_timestamp"))
    if t: return t
    d = str(info.get("upload_date") or "")
    if len(d) == 8 and d.isdigit():
        try: return int(datetime.datetime.strptime(d, "%Y%m%d").replace(tzinfo=datetime.timezone.utc).timestamp())
        except ValueError: pass
    return None


def _iso_ts(s):
    if isinstance(s, (int, float)): return int(s)
    try: return int(datetime.datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())
    except ValueError: return None


def normalise_ytdlp(platform, info):
    """One yt-dlp info dict (from -J) -> the normalised item. followers is channel_follower_count (None when the extractor lacks it)."""
    music = None
    track, artist = info.get("track"), info.get("artist") or ", ".join(info.get("artists") or []) or None
    if track or artist:
        music = {"id": str(info.get("music_id") or info.get("track_id") or "") or None, "title": track, "artist": artist}
    return {"platform": platform, "id": str(info.get("id")), "url": info.get("webpage_url") or info.get("original_url") or info.get("url"),
            "title": info.get("title") or info.get("description") or "", "uploader": info.get("uploader") or info.get("channel"),
            "uploader_id": info.get("uploader_id") or info.get("channel_id"), "followers": _int(info.get("channel_follower_count")),
            "views": _int(info.get("view_count")), "likes": _int(info.get("like_count")), "comments_count": _int(info.get("comment_count")),
            "upload_ts": _ts(info), "duration": info.get("duration"), "width": _int(info.get("width")), "height": _int(info.get("height")),
            "tags": [str(t).lstrip("#") for t in info.get("tags") or []], "music": music}


def _caption_tags(text):
    import re
    return [t.lower() for t in re.findall(r"#(\w+)", text or "")]


def normalise_apify(row):
    """One item of the apify/instagram-hashtag-scraper dataset. Followers are not in this dataset (None)."""
    mi = row.get("musicInfo") or {}
    music = {"id": str(mi.get("audio_id") or "") or None, "title": mi.get("song_name"), "artist": mi.get("artist_name")} if mi else None
    code = row.get("shortCode")
    return {"platform": "instagram", "id": str(row.get("id") or code), "url": row.get("url") or (f"https://www.instagram.com/reel/{code}/" if code else None),
            "title": row.get("caption") or "", "uploader": row.get("ownerUsername"), "uploader_id": str(row.get("ownerId") or "") or None, "followers": None,
            "views": _int(row.get("videoPlayCount") if row.get("videoPlayCount") is not None else row.get("videoViewCount")), "likes": _int(row.get("likesCount")),
            "comments_count": _int(row.get("commentsCount")), "upload_ts": _iso_ts(row.get("timestamp")), "duration": row.get("videoDuration"),
            "width": _int(row.get("dimensionsWidth")), "height": _int(row.get("dimensionsHeight")),
            "tags": [str(t).lower() for t in row.get("hashtags") or []] or _caption_tags(row.get("caption")), "music": music}


def normalise_ig_media(m):
    """One media object of instagram.com/api/v1/tags/web_info/ (sections[].layout_content.medias[].media)."""
    cap = (m.get("caption") or {}).get("text") or ""
    user = m.get("user") or {}
    ma = (((m.get("clips_metadata") or {}).get("music_info") or {}).get("music_asset_info")) or {}
    music = {"id": str(ma.get("audio_cluster_id") or "") or None, "title": ma.get("title"), "artist": ma.get("display_artist")} if ma else None
    code = m.get("code")
    return {"platform": "instagram", "id": str(m.get("pk") or m.get("id") or code), "url": f"https://www.instagram.com/reel/{code}/" if code else None, "title": cap,
            "uploader": user.get("username"), "uploader_id": str(user.get("pk") or "") or None, "followers": _int(user.get("follower_count")),
            "views": _int(m.get("play_count") if m.get("play_count") is not None else m.get("view_count")), "likes": _int(m.get("like_count")),
            "comments_count": _int(m.get("comment_count")), "upload_ts": _int(m.get("taken_at")), "duration": m.get("video_duration"),
            "width": _int(m.get("original_width")), "height": _int(m.get("original_height")), "tags": _caption_tags(cap), "music": music}


# ---------- Apify (paid third-party service the user signed up for; official API, hard spend caps, no workarounds)
_apify = {"ledger": None, "usd": 0.0, "results": 0, "calls": 0, "cap_hit": False, "by_actor": {}, "ig_dropped": 0, "ig_fetched": 0}


def _apify_reset(ledger=None):
    _apify.update({"ledger": ledger, "usd": 0.0, "results": 0, "calls": 0, "cap_hit": False, "by_actor": {}})


@contextlib.contextmanager
def apify_session(ledger=None):
    """Within the block Apify calls are checked against / recorded in `ledger` (a budget.Ledger; None = a process-local counter capped by APIFY_MAX_USD)
    and the process stats (apify_stats) start from zero."""
    prev = dict(_apify, by_actor=dict(_apify["by_actor"]))
    _apify_reset(ledger)
    try: yield
    finally: _apify.clear(); _apify.update(prev)


def apify_stats():
    """{"usd","results","calls","cap_hit","by_actor":{actor:{"usd","results","calls"}}} since the current apify_session began."""
    return {**{k: _apify[k] for k in ("usd", "results", "calls", "cap_hit")}, "usd": round(_apify["usd"], 6),
            "by_actor": {a: dict(v, usd=round(v["usd"], 6)) for a, v in _apify["by_actor"].items()}}


def apify_enabled(): return bool(os.environ.get("APIFY_TOKEN"))


def apify_price(actor): return APIFY_PRICE.get(actor, 0.003)


def _apify_can(est):
    led = _apify["ledger"]
    if led is not None: return led.can_apify(est)
    return _apify["usd"] + est <= B.apify_cap_from_env() + 1e-9


def _apify_note(actor, usd, results):
    if _apify["ledger"] is not None: _apify["ledger"].note_apify(usd, results)
    _apify["usd"] += usd; _apify["results"] += results; _apify["calls"] += 1
    a = _apify["by_actor"].setdefault(actor, {"usd": 0.0, "results": 0, "calls": 0})
    a["usd"] += usd; a["results"] += results; a["calls"] += 1


def apify_request(actor, payload, max_items, max_usd, token, timeout=APIFY_TIMEOUT):
    """The run-sync-get-dataset-items POST: token, maxItems, maxTotalChargeUsd (this call's hard spend limit) and timeout as query parameters."""
    q = urllib.parse.urlencode({"token": token, "maxItems": int(max_items), "maxTotalChargeUsd": f"{max_usd:.4f}", "timeout": int(timeout)})
    return urllib.request.Request(f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items?{q}", data=json.dumps(payload).encode(),
                                  headers={"content-type": "application/json"}, method="POST")


def _real_charge(headers):
    """The charge in USD when the response headers expose one (a header naming apify/usd/charge/cost with a number), else None."""
    try: pairs = list(headers.items()) if headers is not None else []
    except Exception: return None
    for k, v in pairs:
        kl = str(k).lower()
        if ("usd" in kl or "charge" in kl or "cost" in kl) and "limit" not in kl:
            try: return max(0.0, float(v))
            except (TypeError, ValueError): pass
    return None


def _apify_left():
    """USD still available under the APIFY_MAX_USD cap for this run (ledger when present, else the process-local counter)."""
    led = _apify["ledger"]
    if led is not None: return led.apify_left()
    return max(0.0, B.apify_cap_from_env() - _apify["usd"])


def _apify_err_text(body, limit=300):
    """'type: message' of an Apify error body ({"error": {"type","message"}}), else the flattened body; scrubbed, first `limit` chars."""
    try:
        e = json.loads(body).get("error")
        if isinstance(e, dict): body = f"{e.get('type') or ''}: {e.get('message') or ''}".strip(": ")
    except (ValueError, AttributeError): pass
    return re.sub(r"\s+", " ", scrub(body)).strip()[:limit]


def apify_run(actor, payload, max_items, price=None, timeout=APIFY_TIMEOUT):
    """One capped Apify call. -> (rows | None, error | None, capped bool). Checks the spend cap with the estimated cost of max_items BEFORE calling (the ledger check),
    sends maxTotalChargeUsd = the remaining cap (never below APIFY_MIN_CHARGE_USD, the actor minimum; spend is really bounded by maxItems and that check), then records the
    real charge (response header, when exposed) or results x price. On max-total-charge-usd-below-minimum with a $ amount <= the remaining cap, retries once with that amount;
    otherwise the call counts as capped with the full message. A call that failed after it may have started (timeout, network, 5xx) is recorded at the full estimate; a 4xx
    is not charged. Nothing here ever raises; the token never reaches errors/logs."""
    token = os.environ.get("APIFY_TOKEN")
    if not token: return None, "APIFY_TOKEN not set", False
    price = apify_price(actor) if price is None else price
    max_items = max(1, int(max_items)); est = round(max_items * price, 4)
    if not _apify_can(est):
        _apify["cap_hit"] = True
        return None, f"apify cap reached (APIFY_MAX_USD; next call est ${est:.4f})", True
    left = _apify_left()
    max_usd = max(APIFY_MIN_CHARGE_USD, left)
    for attempt in (1, 2):
        req = apify_request(actor, payload, max_items, max_usd, token, timeout)
        try:
            with urllib.request.urlopen(req, timeout=timeout + 30) as r:
                body, headers = r.read().decode("utf-8", "replace"), getattr(r, "headers", None)
            data = json.loads(body)
        except urllib.error.HTTPError as e:
            try: b = e.read().decode("utf-8", "replace")
            except Exception: b = ""
            t = _apify_err_text(b)
            if t: print(f"[autoloop] apify HTTP {e.code} failed: {t}", file=sys.stderr)
            if e.code == 400 and "max-total-charge-usd-below-minimum" in b:
                m = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)", t.split(":", 1)[1] if ":" in t else t)
                need = float(m.group(1)) if m else None
                if attempt == 1 and need is not None and need <= left + 1e-9:
                    max_usd = need; continue
                _apify["cap_hit"] = True
                return None, f"apify: HTTP 400" + (f": {t}" if t else ""), True
            _apify_note(actor, 0.0 if 400 <= e.code < 500 and e.code != 408 else est, 0)
            return None, f"apify: HTTP {e.code}" + (f": {t}" if t else ""), False
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            t = _log_fail("apify network", str(getattr(e, "reason", e))); _apify_note(actor, est, 0); return None, f"apify: network error: {t}", False
        except ValueError:
            _apify_note(actor, est, 0); return None, "apify: response was not JSON", False
        if not isinstance(data, list):
            _apify_note(actor, est, 0); return None, "apify: unexpected response", False
        rows = [r for r in data if isinstance(r, dict) and not r.get("error")][:max_items]
        real = _real_charge(headers)
        _apify_note(actor, min(real, est) if real is not None else round(len(rows) * price, 6), len(rows))
        return rows, None, False
    return None, "apify: retry exhausted", False


def _apify_status(platform, rows_or_items, err, capped, reasons=()):
    st = _status(platform, bool(rows_or_items), None if rows_or_items else "; ".join(list(reasons) + ([err] if err else [])) or None, len(rows_or_items or []))
    if capped and not rows_or_items: st["cap"] = True
    return st


def normalise_tiktok_apify(row):
    """One item of the clockworks/tiktok-scraper dataset (hashtag search). Followers = authorMeta.fans."""
    a, vm, mm = row.get("authorMeta") or {}, row.get("videoMeta") or {}, row.get("musicMeta") or {}
    music = {"id": str(mm.get("musicId") or "") or None, "title": mm.get("musicName"), "artist": mm.get("musicAuthor")} if mm else None
    tags = [str((h.get("name") if isinstance(h, dict) else h) or "").lstrip("#").lower() for h in row.get("hashtags") or []]
    ts = _int(row.get("createTime")) or _iso_ts(row.get("createTimeISO")) if (row.get("createTime") or row.get("createTimeISO")) else None
    return {"platform": "tiktok", "id": str(row.get("id")), "url": row.get("webVideoUrl"), "title": row.get("text") or row.get("title") or "",
            "uploader": a.get("name"), "uploader_id": str(a.get("id") or "") or None, "followers": _int(a.get("fans")), "views": _int(row.get("playCount")),
            "likes": _int(row.get("diggCount")), "comments_count": _int(row.get("commentCount")), "upload_ts": ts, "duration": vm.get("duration"),
            "width": _int(vm.get("width")), "height": _int(vm.get("height")), "tags": [t for t in tags if t] or _caption_tags(row.get("text")), "music": music, "source": "apify"}


# ---------- yt-dlp
def _ytdlp_cmd():
    exe = shutil.which("yt-dlp")
    return [exe] if exe else [sys.executable, "-m", "yt_dlp"]


def _run_json(args, timeout):
    """Runs yt-dlp; returns (parsed JSON or None, error string or None). Never raises. The error carries the last 200 chars of stderr (scrubbed), also printed to stderr."""
    try:
        p = subprocess.run(_ytdlp_cmd() + args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        t = _log_fail("yt-dlp (timeout)", e.stderr if isinstance(e.stderr, str) else "")
        return None, f"yt-dlp timed out after {timeout} s" + (f": {t}" if t else "")
    except (OSError, ValueError) as e:
        _log_fail("yt-dlp (could not run)", str(e)); return None, f"yt-dlp could not run: {tail(str(e))}"
    if p.returncode != 0 and not (p.stdout or "").strip():
        t = _log_fail("yt-dlp", p.stderr or "no output")
        return None, "yt-dlp failed: " + (t or "no output")
    try: return json.loads(p.stdout), None
    except ValueError:
        t = _log_fail("yt-dlp (not JSON)", p.stderr or p.stdout)
        return None, "yt-dlp returned no JSON: " + t


def normalise_flat(platform, e):
    """A flat listing entry (no per-item metadata) -> a normalised item marked metadata_partial. followers/upload_ts stay None unless the entry carries them."""
    it = normalise_ytdlp(platform, {**e, "channel_follower_count": e.get("channel_follower_count")})
    it["url"] = e.get("webpage_url") or e.get("url") or (f"https://www.youtube.com/shorts/{e['id']}" if platform == "youtube" and e.get("id") else None)
    it["uploader"] = e.get("uploader") or e.get("channel") or e.get("uploader_id")
    it["metadata_partial"] = True
    return it


def _ytdlp_listing(platform, list_url, n):
    """Flat listing of list_url (ids/urls only), then full metadata of each entry. -> (items, status). The first listing failure fails the platform;
    a single failed item is skipped and counted in the reason."""
    wait(platform)
    data, err = _run_json(["-J", "--flat-playlist", "--skip-download", "--no-warnings", "--playlist-end", str(n), list_url], LIST_TIMEOUT)
    if err: return [], _status(platform, False, err)
    entries = [e for e in (data.get("entries") or []) if isinstance(e, dict)] if isinstance(data, dict) else []
    if not entries: return [], _status(platform, False, "listing returned no entries")
    items, failed, partial, last_err = [], 0, 0, None
    for e in entries[:n]:
        url = e.get("webpage_url") or e.get("url") or (f"https://www.youtube.com/shorts/{e['id']}" if platform == "youtube" and e.get("id") else None)
        info = None
        if url:
            wait(platform)
            info, err = _run_json(["-J", "--skip-download", "--no-warnings", "--no-playlist", url], META_TIMEOUT)
            if err or not isinstance(info, dict): info, last_err = None, err or last_err
        if info is not None: items.append(normalise_ytdlp(platform, info)); continue
        if e.get("id") and url:   # use what the flat listing already gave us; no retry with another client
            items.append(normalise_flat(platform, e)); partial += 1
        else: failed += 1
    if not items: return [], _status(platform, False, f"no item metadata could be fetched ({failed} failed)" + (f": {last_err}" if last_err else ""))
    notes = []
    if partial: notes.append(f"{partial} of {len(entries[:n])} items metadata_partial (flat listing only)" + (f": {last_err}" if last_err else ""))
    if failed: notes.append(f"{failed} of {len(entries[:n])} items skipped")
    return items, _status(platform, True, "; ".join(notes) or None, len(items))


def _tag(s): return str(s or "").strip().lstrip("#").replace(" ", "")


def youtube_shorts(query_or_tag, n=10):
    """Recent Shorts for a hashtag ("#cats" or "cats" -> /hashtag/cats/shorts) or, when the text has spaces or starts with "search:", a search
    (ytsearchdate<n>:<query> #shorts). Views, upload time, channel followers, duration, tags and title come from per-item metadata."""
    q = str(query_or_tag or "").strip()
    if not q: return [], _status("youtube", False, "empty query")
    if q.startswith("search:") or " " in q:
        url = f"ytsearchdate{n}:{q.removeprefix('search:').strip()} #shorts"
    else:
        url = f"https://www.youtube.com/hashtag/{urllib.parse.quote(_tag(q))}/shorts"
    return _ytdlp_listing("youtube", url, n)


def tiktok_tag(tag, n=10):
    """Videos of a TikTok tag. APIFY_TOKEN set -> the clockworks/tiktok-scraper actor (no video downloads); otherwise, or when Apify fails, yt-dlp's tag extractor
    (whose failure is recorded in the status). followers = authorMeta.fans (Apify) or channel_follower_count; music from musicMeta / track+artist."""
    t = _tag(tag)
    if not t: return [], _status("tiktok", False, "empty tag")
    reasons, capped = [], False
    if apify_enabled():
        wait("tiktok")
        rows, err, capped = apify_run(TIKTOK_ACTOR, {"hashtags": [t.lower()], "resultsPerPage": n, "shouldDownloadVideos": False, "shouldDownloadCovers": False,
                                                     "shouldDownloadSubtitles": False}, n)
        items = [normalise_tiktok_apify(r) for r in rows or [] if r.get("webVideoUrl")][:n]
        if items: return items, _status("tiktok", True, None, len(items))
        reasons.append(err or "apify: no items")
    items, st = _ytdlp_listing("tiktok", f"https://www.tiktok.com/tag/{urllib.parse.quote(t)}", n)
    if reasons:
        st["reason"] = "; ".join(reasons + ([st["reason"]] if st.get("reason") else []))
        if capped and not st["ok"]: st["cap"] = True
    return items, st


# ---------- instagram
def _http_json(req, timeout=HTTP_TIMEOUT):
    """-> (parsed JSON, None) or (None, reason). Never raises. Failures carry the last 200 chars of the body (scrubbed) and are printed to stderr."""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read().decode("utf-8", "replace")), None
    except urllib.error.HTTPError as e:
        try: body = e.read().decode("utf-8", "replace")
        except Exception: body = ""
        t = _log_fail(f"HTTP {e.code}", body)
        return None, f"HTTP {e.code}" + (f": {t}" if t else "")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        t = _log_fail("network", str(getattr(e, "reason", e))); return None, f"network error: {t}"
    except ValueError: return None, "response was not JSON"


def _ig_is_video(r):
    """A reel/video row: has a videoUrl and, when the row names a type, that type is Video."""
    if not r.get("videoUrl"): return False
    t = r.get("type")
    return t is None or str(t).strip().lower() == "video"


def ig_results_limit(n): return max(int(n), min(2 * int(n), IG_APIFY_MAX))


def _ig_apify_rows(tag, n, videos_only=False):
    """-> (raw rows | None, error | None, capped). Hashtag posts from apify/instagram-hashtag-scraper (the keyword-search toggle stays off). The "reels only" input
    ("resultsType": "reels") is not honoured reliably, so with videos_only we ask for 2x the wanted count (within IG_APIFY_MAX) and drop rows without a video
    BEFORE returning; the number dropped is left in _apify["ig_dropped"] for the caller."""
    limit = ig_results_limit(n) if videos_only else n
    rows, err, capped = apify_run(APIFY_ACTOR, {"hashtags": [tag], "resultsType": "reels", "resultsLimit": limit}, limit)
    _apify["ig_dropped"], _apify["ig_fetched"] = 0, len(rows or [])
    if videos_only and rows:
        kept = [r for r in rows if _ig_is_video(r)]
        _apify["ig_dropped"] = len(rows) - len(kept); rows = kept
    return rows, err, capped


def _ig_public(tag, n):
    req = urllib.request.Request("https://www.instagram.com/api/v1/tags/web_info/?tag_name=" + urllib.parse.quote(tag),
                                 headers={"User-Agent": BROWSER_UA, "x-ig-app-id": IG_APP_ID, "Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"})
    data, err = _http_json(req)
    if err: return None, "public endpoint: " + err, []
    d = (data or {}).get("data") if isinstance(data, dict) else None
    if not isinstance(d, dict): return None, "public endpoint: no data (login wall or changed format)", []
    related = [str(r.get("name") if isinstance(r, dict) else r).lstrip("#").lower() for r in d.get("related_tags") or []]
    out, seen = [], set()
    for part in ("top", "recent"):
        for s in (d.get(part) or {}).get("sections") or []:
            for m in ((s.get("layout_content") or {}).get("medias") or []):
                m = m.get("media") or {}
                if m.get("media_type") not in (2, None) and not m.get("play_count"): continue   # videos / reels only
                it = normalise_ig_media(m)
                if it["id"] not in seen: seen.add(it["id"]); out.append(it)
    return out[:n], None, [r for r in related if r]


def instagram_tag(tag, n=10):
    """Instagram reels for a hashtag. APIFY_TOKEN set -> the Apify actor (run-sync-get-dataset-items); otherwise, or when Apify fails, the public web_info
    endpoint; both failing -> ([], status ok False with both reasons). Apify rows carry no follower counts."""
    t = _tag(tag).lower()
    if not t: return [], _status("instagram", False, "empty tag")
    reasons, token, capped = [], os.environ.get("APIFY_TOKEN"), False
    wait("instagram")
    if token:
        rows, err, capped = _ig_apify_rows(t, n)
        items = [normalise_apify(r) for r in rows or []][:n]
        if items: return items, _status("instagram", True, None, len(items))
        reasons.append(err or "apify: no items")
        wait("instagram")
    else: reasons.append("APIFY_TOKEN not set")
    items, err, related = _ig_public(t, n)
    if items:
        st = _status("instagram", True, "; ".join(reasons) if token else None, len(items)); st["related_tags"] = related
        return items, st
    reasons.append(err or "public endpoint: no reels for this tag")
    st = _status("instagram", False, "; ".join(reasons)); st["related_tags"] = related
    if capped: st["cap"] = True
    return [], st


# ---------- Play Store
PLAYSTORE_CATEGORIES = {
    "health & fitness": "workout fitness tracker", "food & drink": "recipes meal planner", "personal finance": "budget money saving",
    "education / language learning": "language learning", "productivity": "habit tracker planner", "pets": "dog cat pet care",
    "parenting": "baby parenting tracker", "beauty": "skincare makeup beauty",
}


def playstore_scan(categories=None, top_apps=5, search=None, app=None):
    """One keyword search per category; for the top `top_apps` hits the app page gives minInstalls. Returns
    {name: {"keyword","apps":int,"installs":int}}; {} when the library or Play Store is unreachable (playstore_scan_status gives the reason).
    The summed minInstalls of the top apps is the audience proxy. search/app are injectable for tests."""
    out, _ = playstore_scan_status(categories, top_apps, search, app)
    return out


def playstore_scan_status(categories=None, top_apps=5, search=None, app=None):
    """-> (result, status): result {} on total failure; status {"platform":"playstore","ok","reason","count"} (count = categories scanned)."""
    cats = categories or PLAYSTORE_CATEGORIES
    if search is None or app is None:
        try:
            from google_play_scraper import app as _app, search as _search
        except Exception as e: return {}, _status("playstore", False, f"google-play-scraper not usable: {str(e)[:200]}")
        search, app = search or _search, app or _app
    res, errors = {}, []
    for name, kw in cats.items():
        try:
            wait("playstore")
            hits = search(kw, n_hits=30) or []
            installs = 0
            for h in hits[:top_apps]:
                if h.get("minInstalls") is not None: installs += int(h["minInstalls"] or 0); continue
                wait("playstore")
                try: installs += int((app(h["appId"]) or {}).get("minInstalls") or 0)
                except Exception: pass
            res[name] = {"keyword": kw, "apps": len(hits), "installs": installs}
        except Exception as e: errors.append(f"{name}: {str(e)[:100]}")
        if len(errors) >= 2 and not res: break   # unreachable: stop early instead of 8 slow failures
    if not res: return {}, _status("playstore", False, "; ".join(errors) or "no results")
    return res, _status("playstore", True, "; ".join(errors) or None, len(res))


# ---------- instagram media (ingest only): listing rows that also carry the video URL and comments
def _ig_row_comments(rows):
    out = []
    for c in (rows or [])[:10]:
        if not isinstance(c, dict): continue
        owner = c.get("ownerUsername") or (c.get("user") or {}).get("username") or c.get("owner")
        if isinstance(owner, dict): owner = owner.get("username")
        out.append({"text": c.get("text") or "", "likes": _int(c.get("likesCount") if c.get("likesCount") is not None else c.get("comment_like_count")) or 0, "author": owner})
    return out


def _ig_media_apify(tag, n):
    rows, err, capped = _ig_apify_rows(tag, n, videos_only=True)
    if rows is None: return None, err, capped
    return [{"item": normalise_apify(r), "video_url": r.get("videoUrl"), "comments": _ig_row_comments(r.get("latestComments"))} for r in rows][:n], None, capped


def _ig_media_public(tag, n):
    req = urllib.request.Request("https://www.instagram.com/api/v1/tags/web_info/?tag_name=" + urllib.parse.quote(tag),
                                 headers={"User-Agent": BROWSER_UA, "x-ig-app-id": IG_APP_ID, "Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"})
    data, err = _http_json(req)
    if err: return None, "public endpoint: " + err
    d = (data or {}).get("data") if isinstance(data, dict) else None
    if not isinstance(d, dict): return None, "public endpoint: no data (login wall or changed format)"
    out, seen = [], set()
    for part in ("top", "recent"):
        for s in (d.get(part) or {}).get("sections") or []:
            for m in ((s.get("layout_content") or {}).get("medias") or []):
                m = m.get("media") or {}
                if m.get("media_type") not in (2, None) and not m.get("play_count"): continue
                it = normalise_ig_media(m)
                if it["id"] in seen: continue
                seen.add(it["id"])
                vurl = m.get("video_url") or next((v.get("url") for v in m.get("video_versions") or [] if isinstance(v, dict) and v.get("url")), None)
                out.append({"item": it, "video_url": vurl, "comments": _ig_row_comments(m.get("preview_comments"))})
    return out[:n], None


def instagram_media(tag, n=10):
    """Like instagram_tag, but returns ([{"item": normalised item, "video_url": str|None, "comments": [{"text","likes","author"}]}], status).
    Apify (APIFY_TOKEN) first, then the public endpoint; video_url is None where the source does not carry one."""
    t = _tag(tag).lower()
    if not t: return [], _status("instagram", False, "empty tag")
    reasons, token, capped = [], os.environ.get("APIFY_TOKEN"), False
    wait("instagram")
    dropped = fetched = 0
    if token:
        rows, err, capped = _ig_media_apify(t, n)
        dropped, fetched = _apify.get("ig_dropped", 0), _apify.get("ig_fetched", 0)
        if rows:
            st = _status("instagram", True, None, len(rows)); st["dropped_non_video"], st["fetched"] = dropped, fetched
            return rows, st
        reasons.append(err or ("apify: no video items" if dropped else "apify: no items")); wait("instagram")
    else: reasons.append("APIFY_TOKEN not set")
    rows, err = _ig_media_public(t, n)
    if rows:
        st = _status("instagram", True, "; ".join(reasons) if token else None, len(rows)); st["dropped_non_video"], st["fetched"] = dropped, fetched
        return rows, st
    reasons.append(err or "public endpoint: no reels for this tag")
    st = _status("instagram", False, "; ".join(reasons)); st["dropped_non_video"], st["fetched"] = dropped, fetched
    if capped: st["cap"] = True
    return [], st


# ---------- probe: one cheap end-to-end check per platform (python -m engine.autoloop.platforms probe)
PROBE_TAG = "fitness"
PROBE_URLS = {"youtube": f"https://www.youtube.com/hashtag/{PROBE_TAG}/shorts", "tiktok": f"https://www.tiktok.com/tag/{PROBE_TAG}"}


def _step(ok, reason=None, stderr_tail=None, **extra): return {"ok": bool(ok), "reason": reason, "stderr_tail": stderr_tail or None, **extra}


def _raw(args, timeout):
    """-> (CompletedProcess or None, error). Never raises."""
    try: return subprocess.run(_ytdlp_cmd() + args, capture_output=True, text=True, timeout=timeout), None
    except subprocess.TimeoutExpired as e: return None, f"timed out after {timeout} s: {tail(e.stderr if isinstance(e.stderr, str) else '')}"
    except (OSError, ValueError) as e: return None, f"could not run: {tail(str(e))}"


def _probe_ytdlp(platform):
    steps, url = {}, None
    wait(platform)
    p, err = _raw(["-J", "--flat-playlist", "--skip-download", "--no-warnings", "--playlist-end", "3", PROBE_URLS[platform]], LIST_TIMEOUT)
    entries = []
    if p is not None and p.stdout.strip():
        try: d = json.loads(p.stdout); entries = [e for e in (d.get("entries") or []) if isinstance(e, dict)] if isinstance(d, dict) else []
        except ValueError: err = err or "listing was not JSON"
    for e in entries[:3]:
        url = url or e.get("webpage_url") or e.get("url") or (f"https://www.youtube.com/shorts/{e['id']}" if platform == "youtube" and e.get("id") else None)
    st = tail(p.stderr) if p is not None else None
    steps["list"] = _step(bool(entries), None if entries else (err or "listing returned no entries"), st, count=len(entries[:3]))
    if st and not entries: _log_fail(f"probe {platform} list", st)
    if url:
        wait(platform)
        p, err = _raw(["-J", "--skip-download", "--no-warnings", "--no-playlist", url], META_TIMEOUT)
        ok = p is not None and p.returncode == 0 and bool(p.stdout.strip())
        steps["metadata"] = _step(ok, None if ok else (err or f"exit {p.returncode}"), tail(p.stderr) if p is not None else None)
        wait(platform)
        tmp = tempfile.mkdtemp(prefix="autoloop_probe_", dir="/tmp")
        try:
            p, err = _raw(["--no-playlist", "--no-warnings", "-f", "b/best", "-o", os.path.join(tmp, "%(id)s.%(ext)s"), url], 180)
            files = [f for f in os.listdir(tmp) if not f.endswith((".part", ".ytdl"))]
            ok = bool(files) and p is not None and p.returncode == 0
            size = sum(os.path.getsize(os.path.join(tmp, f)) for f in files)
            steps["download"] = _step(ok, None if ok else (err or f"exit {p.returncode}, no media file"), tail(p.stderr) if p is not None else None, bytes=size)
        finally: shutil.rmtree(tmp, ignore_errors=True)
    else:
        for k in ("metadata", "download"): steps[k] = _step(False, "skipped: no item to test", None)
    for k in ("metadata", "download"):
        if not steps[k]["ok"]: _log_fail(f"probe {platform} {k}", steps[k]["stderr_tail"] or steps[k]["reason"])
    return steps


def _probe_instagram():
    items, st = instagram_tag(PROBE_TAG, 3)
    steps = {"list": _step(bool(items), None if items else st.get("reason"), None, count=len(items))}
    full = [i for i in items if i.get("views") is not None or i.get("uploader")]
    steps["metadata"] = _step(bool(full), None if full else ("no items to inspect" if not items else "items carry no metadata"), None)
    steps["download"] = _step(False, "not attempted for instagram", None)
    return steps


def probe(out_dir=None):
    """-> {"generated_at","platforms":{name:{"list","metadata","download"}}}; also written to <out_dir>/probe.json (default data/autoloop). Downloads go to a temp dir under /tmp, are deleted and are not counted in the ledger."""
    platforms = {}
    for name in ("youtube", "tiktok"):
        try: platforms[name] = _probe_ytdlp(name)
        except Exception as e: platforms[name] = {"list": _step(False, f"probe error: {tail(str(e))}")}
    try: platforms["instagram"] = _probe_instagram()
    except Exception as e: platforms["instagram"] = {"list": _step(False, f"probe error: {tail(str(e))}")}
    doc = {"generated_at": int(time.time()), "tag": PROBE_TAG, "platforms": platforms}
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "autoloop")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "probe.json"), "w") as fh: json.dump(doc, fh, indent=1, ensure_ascii=False)
    return doc


def probe_table(doc):
    rows = [f"{'platform':<10} {'step':<9} {'ok':<5} reason / stderr tail"]
    for pl, steps in doc["platforms"].items():
        for k, s in steps.items():
            rows.append(f"{pl:<10} {k:<9} {'yes' if s['ok'] else 'NO':<5} {s.get('reason') or ''} {('| ' + s['stderr_tail']) if s.get('stderr_tail') else ''}".rstrip())
    return "\n".join(rows)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] != ["probe"]: print("usage: python -m engine.autoloop.platforms probe", file=sys.stderr); return 2
    print(probe_table(probe())); return 0


if __name__ == "__main__":
    raise SystemExit(main())
