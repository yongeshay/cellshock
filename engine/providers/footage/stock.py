"""Real footage for every shot. Searches free sources in order, scores 4 frames of each candidate against the
shot's target with CLIP (engine/retrieval.py), cuts a 2-4 s vertical, silent clip around the best frame of the best clip at or above the threshold, and has a vision model
(engine/vision.py, with failover) look at 3 frames of that CUT clip once for subject and watermark. Credits are recorded.

Sources: archive (Internet Archive, no key), wikimedia (Wikimedia Commons, no key; refuses video downloads from cloud servers),
pexels (PEXELS_API_KEY), pixabay (PIXABAY_API_KEY), mixkit (no key; its pages are parsed, there is no API), youtube (yt-dlp, no key)."""
import json, os, random, re, subprocess, urllib.parse, urllib.request
from engine.providers import Provider, provider

UA = {"User-Agent": "Studio/1.0 (footage research; github.com/yongeshay/cellshock)"}
SOURCES = ["wikimedia", "pexels", "pixabay", "mixkit", "archive", "youtube"]


def _get(url, headers=None, timeout=40, tries=4):
    """GET with a polite wait when the server says it is busy (429/503)."""
    import time, urllib.error
    for k in range(tries):
        from engine.retrieval import web_headers   # browser User-Agent + Referer for Pixabay / Mixkit, the Studio UA elsewhere
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=web_headers(url, headers)), timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or k == tries - 1: raise
            time.sleep(min(60, float(e.headers.get("Retry-After") or 0) or 10 * (k + 1)))


def _json(url, headers=None): return json.loads(_get(url, headers))


def pick_file(files):
    """The smallest rendition whose short side is at least 1080 px, or else the largest one there is."""
    files = [f for f in files if f.get("url") and f.get("w") and f.get("h")]
    if not files: return None
    big = [f for f in files if min(f["w"], f["h"]) >= 1080]
    return min(big, key=lambda f: f["w"] * f["h"]) if big else max(files, key=lambda f: f["w"] * f["h"])


def probe_rendition(vids):
    """URL of Pixabay's "medium" (else "small", else "tiny") rendition: small enough to probe quickly. The cut still uses the best one (pick_file)."""
    for k in ("medium", "small", "tiny"):
        x = (vids or {}).get(k)
        if isinstance(x, dict) and x.get("url"): return x["url"]
    return None


def slugify(q): return re.sub(r"[^a-z0-9]+", "-", str(q).lower()).strip("-")


def parse_mixkit(html, n=12):
    """Candidates from a Mixkit listing page. No API and no stable markup, so this is tolerant: every assets.mixkit.co file URL is grouped by the numeric id
    in its name (/videos/<id>/<id>-720.mp4, videos/preview/mixkit-<slug>-<id>-large.mp4, ...) and every /free-stock-video/<slug>-<id>/ link gives page and title."""
    import html as H
    text = html.replace("\\/", "/").replace("\u002F", "/").replace("\u0026", "&")
    items, order = {}, []
    def item(i):
        if i not in items: items[i] = {"mp4": [], "img": [], "page": None, "slug": None, "title": None, "pos": None}; order.append(i)
        return items[i]
    for m in re.finditer(r'https?://assets\.mixkit\.co/[^"\'\s<>)\\,]+', text):
        u = m.group(0).rstrip(".;"); low = u.lower().split("?")[0]
        mi = re.search(r"/videos/(\d+)/", low) or re.search(r"-(\d+)(?:-[a-z0-9]+)?\.(?:mp4|webm|jpe?g|png|webp)$", low)
        if not mi: continue
        it = item(mi.group(1)); it["pos"] = m.start() if it["pos"] is None else it["pos"]
        if low.endswith((".mp4", ".webm")): it["mp4"].append(u)
        elif low.endswith((".jpg", ".jpeg", ".png", ".webp")): it["img"].append(u)
    for m in re.finditer(r'<a\b[^>]*?href=["\'](?:https?://mixkit\.co)?/free-stock-video/([a-z0-9-]*?)-(\d+)/?["\'][^>]*>(.*?)</a>', text, re.S | re.I):
        it = item(m.group(2)); it["slug"] = it["slug"] or m.group(1); it["page"] = it["page"] or f"https://mixkit.co/free-stock-video/{m.group(1)}-{m.group(2)}/"
        tag = re.search(r'(?:title|aria-label)=["\']([^"\']+)["\']', m.group(0)[:m.group(0).find(">") + 1] if ">" in m.group(0) else "")
        inner = H.unescape(re.sub(r"<[^>]+>", " ", m.group(3))); inner = re.sub(r"\s+", " ", inner).strip()
        if not it["title"]: it["title"] = H.unescape(tag.group(1)).strip() if tag else (inner if 2 < len(inner) < 120 else None)
        it["pos"] = m.start() if it["pos"] is None else it["pos"]
    def rank(u):
        m = re.search(r"-(\d{3,4})\.(?:mp4|webm)", u.lower())
        return (1, int(m.group(1))) if m else (0, 0)                      # numbered renditions beat previews; a bigger number is a better file
    out = []
    for i in order:
        it = items[i]
        if not it["mp4"]: continue
        files = sorted(dict.fromkeys(it["mp4"]), key=rank); best = files[-1]
        probe = next((u for u in files if re.search(r"-720\.", u)), None) or files[0]
        title = it["title"] or (it["slug"] or f"mixkit {i}").replace("-", " ")
        win = text[max(0, (it["pos"] or 0) - 200):(it["pos"] or 0) + 1500]
        dm = re.search(r'duration["\'=:\s]+(?:PT)?(\d+(?:\.\d+)?)', win, re.I); dur = float(dm.group(1)) if dm and 0 < float(dm.group(1)) < 3600 else None
        out.append({"id": f"mx:{i}", "source": "Mixkit", "title": title[:80], "author": "Mixkit", "license": "Mixkit Free License",
                    "url": it["page"] or f"https://mixkit.co/free-stock-video/{it['slug'] or ''}-{i}/".replace("/-", "/"), "thumb": it["img"][0] if it["img"] else None,
                    "fetch": best, "probe_url": probe, "duration": dur, "vertical": False, "w": None, "h": None})
        if len(out) >= n: break
    return out


def window_start(d, need, centre=None):
    """Start of the `need`-second window inside a clip of d seconds, centred on `centre` (the best-scoring frame; default the middle), kept inside the clip."""
    if not d or d <= need: return 0.0
    return max(0.0, min((d / 2 if centre is None else centre) - need / 2, d - need))


def vertical_first(cands):
    """Vertical clips ahead of the rest; order otherwise unchanged."""
    return [c for c in cands if c.get("vertical")] + [c for c in cands if not c.get("vertical")]


@provider("footage", "stock", "Real footage (free sources + YouTube)", "Scores 12 candidate clips per shot against what the shot should show and keeps the best. No clip is used twice.",
          {"sources": {"type": "text", "label": "Sources, in order: the first is the primary, the rest fill in (pexels, pixabay, mixkit, archive, wikimedia, youtube)", "default": "pexels, pixabay, mixkit, archive"},
           "science_sources": {"type": "text", "label": "Sources for science shots", "default": "pexels, pixabay, mixkit, archive"},
           "youtube_license": {"type": "select", "label": "YouTube clips allowed", "choices": ["creative_commons", "any"], "default": "creative_commons"},
           "wide_subjects": {"type": "select", "label": "Subject wider than a vertical frame: show it whole over a blurred backdrop (fit) or pan sideways across it (pan)", "choices": ["fit", "pan"], "default": "fit"},
           "candidates": {"type": "number", "label": "Candidates scored per shot", "default": 12, "min": 1, "max": 24, "step": 1}})
class Stock(Provider):
    is_footage = True

    # ---------- search: each returns [{id, source, title, author, license, url, thumb, fetch}] ----------
    def s_wikimedia(self, q, n):
        if getattr(self, "wm_blocked", False): return []
        r = _json("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search",
              "gsrsearch": f"{q} filetype:video", "gsrnamespace": 6, "gsrlimit": n, "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": 480}))
        out = []
        for p in (r.get("query", {}).get("pages", {}) or {}).values():
            ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
            strip = lambda k: re.sub(r"<[^>]+>", "", (md.get(k) or {}).get("value", ""))[:80]
            if ii.get("url"):
                out.append({"id": f"wm:{p['pageid']}", "source": "Wikimedia Commons", "title": p["title"][5:], "author": strip("Artist"), "license": strip("LicenseShortName"),
                            "url": ii.get("descriptionurl", ii["url"]), "thumb": ii.get("thumburl"), "fetch": ii["url"], "duration": ii.get("duration") or None})
        return out

    def s_archive(self, q, n):
        """Internet Archive: no key, and it allows reading a few seconds from the middle of a file."""
        query = f"({q}) AND mediatype:movies AND -collection:(tvnews OR tvarchive OR podcasts)"
        r = _json("https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(
            {"q": query, "fl[]": ["identifier", "title", "creator", "licenseurl"], "rows": n * 5, "output": "json"}, doseq=True))
        out, long = [], []   # short files (one subject, like stock clips) first; long films only fill the gaps
        for d in r.get("response", {}).get("docs", []):
            if len(out) >= n: break
            try: files = _json(f"https://archive.org/metadata/{d['identifier']}/files").get("result", [])
            except Exception as e: print("archive metadata failed:", e); continue
            vids = []
            for f in files:
                if not str(f.get("name", "")).lower().endswith(".mp4"): continue
                parts = [float(x) for x in str(f.get("length") or "0").split(":") if x.replace(".", "", 1).isdigit()]
                secs = sum(v * 60 ** k for k, v in enumerate(reversed(parts)))
                if 2 <= secs <= 1800: vids.append((int(f.get("size") or 0), secs, f["name"]))
            if not vids: continue
            _, secs, name = sorted(vids)[0]   # smallest mp4: quickest to read
            creator = d.get("creator"); creator = ", ".join(creator) if isinstance(creator, list) else (creator or "")
            (out if secs <= 120 else long).append({"id": f"ia:{d['identifier']}", "source": "Internet Archive", "title": str(d.get("title", ""))[:80], "author": creator[:80],
                        "license": d.get("licenseurl") or "see item page", "url": f"https://archive.org/details/{d['identifier']}",
                        "thumb": f"https://archive.org/services/img/{d['identifier']}", "duration": secs,
                        "fetch": f"https://archive.org/download/{d['identifier']}/{urllib.parse.quote(name)}"})
        return (out + long)[:n]

    def s_pexels(self, q, n):
        """Pexels: vertical clips first, then any orientation to fill the pool."""
        k = os.environ.get("PEXELS_API_KEY")
        if not k: return []
        out, seen = [], set()
        for extra in ({"orientation": "portrait"}, {}):
            if len(out) >= n: break
            r = _json("https://api.pexels.com/videos/search?" + urllib.parse.urlencode({"query": q, "per_page": min(80, n), "size": "medium", **extra}), {"Authorization": k})
            for v in r.get("videos", []):
                f = pick_file([{"w": x.get("width"), "h": x.get("height"), "url": x.get("link")} for x in v.get("video_files", [])])
                if not f or v["id"] in seen or len(out) >= n: continue
                seen.add(v["id"])
                out.append({"id": f"px:{v['id']}", "source": "Pexels", "title": q, "author": v.get("user", {}).get("name", ""), "license": "Pexels License",
                            "url": v.get("url"), "thumb": v.get("image"), "fetch": f["url"], "duration": float(v["duration"]) if v.get("duration") else None,
                            "vertical": f["h"] > f["w"], "w": f["w"], "h": f["h"]})
        return out

    def s_pixabay(self, q, n):
        """Pixabay: the API cannot filter by orientation, so ask for more and put the vertical clips first."""
        k = os.environ.get("PIXABAY_API_KEY")
        if not k: return []
        r = _json("https://pixabay.com/api/videos/?" + urllib.parse.urlencode({"key": k, "q": q, "per_page": max(3, min(200, n * 3)), "safesearch": "true"}))
        out = []
        for v in r.get("hits", []):
            vids = v.get("videos") or {}
            f = pick_file([{"w": x.get("width"), "h": x.get("height"), "url": x.get("url"), "thumb": x.get("thumbnail")} for x in vids.values() if isinstance(x, dict)])
            if f:
                out.append({"id": f"pb:{v['id']}", "source": "Pixabay", "title": v.get("tags", q), "author": v.get("user", ""), "license": "Pixabay Content License",
                            "url": v.get("pageURL"), "thumb": f.get("thumb"), "fetch": f["url"], "probe_url": probe_rendition(vids) or f["url"],
                            "duration": float(v["duration"]) if v.get("duration") else None, "vertical": f["h"] > f["w"], "w": f["w"], "h": f["h"]})
        return vertical_first(out)[:n]

    def s_mixkit(self, q, n):
        """Mixkit (no key, no API): fetch the search listing page and parse it (parse_mixkit). Any failure returns [] and says why in the log."""
        import urllib.error
        slug = slugify(q)
        if not slug: return []
        pages = [f"https://mixkit.co/free-stock-video/{slug}/", f"https://mixkit.co/free-stock-video/discover/{slug}/"]
        for k, url in enumerate(pages):
            try: html = _get(url, timeout=40, tries=2).decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                print(f"mixkit: HTTP {e.code} for {url}")
                if e.code == 404 and k == 0: continue
                return []
            except Exception as e: print(f"mixkit: could not fetch {url}: {e}"); return []
            out = parse_mixkit(html, n)
            if not out: print(f"mixkit: no videos found in {url} ({len(html)} bytes; page layout changed, or nothing matches '{q}')")
            return vertical_first(out)[:n]
        return []

    def s_youtube(self, q, n):
        if getattr(self, "yt_blocked", False): return []
        cc = self.cfg["youtube_license"] == "creative_commons"
        url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q, **({"sp": "EgIwAQ=="} if cc else {})})
        r = subprocess.run(["yt-dlp", "--flat-playlist", "-J", "--playlist-end", str(n), url], capture_output=True, text=True, timeout=120)
        if r.returncode: print("youtube search failed:", r.stderr[-300:]); return []
        out = []
        for e in json.loads(r.stdout).get("entries", [])[:n]:
            if not e.get("id") or (e.get("duration") or 0) > 3600 or (e.get("duration") or 99) < 6: continue
            out.append({"id": f"yt:{e['id']}", "source": "YouTube", "title": e.get("title", ""), "author": e.get("channel") or e.get("uploader", ""),
                        "license": "Creative Commons (CC BY)" if cc else "YouTube (unlicensed)", "url": f"https://www.youtube.com/watch?v={e['id']}",
                        "thumb": f"https://i.ytimg.com/vi/{e['id']}/hqdefault.jpg", "fetch": None, "duration": e.get("duration")})
        return out

    # ---------- main ----------
    def find(self, scenes, durs, folder, brain=None, log=print, threshold=None, embedder=None, vision=None, only=None, exclude=(), deadline=None):
        """Scores a pool of candidates per shot against the shot's `target` (see engine/retrieval.py). Sets self.retrieval and self.pool.
        only: a list of beat numbers to work on (the rest are left alone); exclude: clip ids other beats already hold, never chosen here.
        engine/beats.py runs one beat this way in its own job, and re-runs a beat in the render job.
        deadline: a time.monotonic() value; the per-beat time budget (see retrieval.match)."""
        from engine import retrieval as R
        os.makedirs(f"{folder}/clips", exist_ok=True)
        order = lambda sci: [x.strip() for x in self.cfg["science_sources" if sci else "sources"].split(",") if x.strip() in SOURCES]
        beats = [{"beat": i, "target": s.get("target") or R.derive_target(s), "query": (s.get("shot") or {}).get("query") or s.get("target") or R.derive_target(s),
                  "alts": (s.get("shot") or {}).get("alts") or [], "science": (s.get("shot") or {}).get("science"), "subject": s.get("subject")}
                 for i, s in enumerate(scenes) if (s.get("target") or (s.get("shot") or {}).get("query")) and (only is None or i in only)]
        if not beats: self.retrieval = {}; return []
        n = int(self.cfg["candidates"])

        def search(q, want, b):
            out = []
            for src in order(b.get("science")):          # first source is the primary; the next ones only fill what is missing
                try: out += vertical_first(getattr(self, f"s_{src}")(q, want - len(out)))
                except Exception as e: print(f"{src} search failed for '{q}': {e}")
                if len(out) >= want: break
            return out

        def fetch_probe(c):
            if c.get("fetch"):
                wm = c["source"] == "Wikimedia Commons"
                if wm and getattr(self, "wm_blocked", False): return {"duration": c.get("duration"), "frame": None, "motion": None}
                got = R.probe(c.get("probe_url") or c["fetch"], c.get("duration"), tries=1 if wm else 3)
                if wm and got["frame"] is None and R.ERRORS and "429" in R.ERRORS[-1]:   # Wikimedia asks cloud servers not to pull its videos: stop at once
                    self.wm_blocked = True; log("Wikimedia Commons refuses video downloads from this computer; skipping it for this video")
                return got
            c["frame_from"] = "thumbnail"
            frame = R.image_from_bytes(_get(c["thumb"])) if c.get("thumb") else None   # YouTube: only the thumbnail can be seen before download
            return {"duration": c.get("duration"), "frame": frame, "motion": None}

        from engine import watermark, vision as V
        from engine import confirm as confirmation
        vis = vision or V.Vision(getattr(brain, "cfg", None), primary=brain)   # the brain first, then openai_compat / claude when their keys are set
        can_look = vis.available()
        if not can_look: log("No vision model is available; clips are chosen by CLIP score alone (not checked for subject or watermark)")
        def accept(b, c):                          # cut and reframe, then ONE look at 3 frames of the 9:16 CUT: subject (the reframe can crop it away) and watermark
            out = f"{folder}/clips/{b['beat']:02d}.mp4"
            if not self.cut(c, durs[b["beat"]] + 0.6, out): return False
            if not can_look: c["vision"] = {"action": "ok", "unchecked": "no vision model available"}; return True
            span = min(durs[b["beat"]] + 0.6, (getattr(self, "shown", None) or {}).get(b["beat"], durs[b["beat"]]))   # what the reel shows: from the cut's first frame, as long as the voice (a beat job only estimates it: self.shown)
            c["vision"] = v = confirmation.check_clip(vis, watermark.sample(out, span=span), b["target"], b.get("subject"))
            v["span"] = [0.0, round(span, 2)]
            if v.get("action") == "reject":
                try: os.remove(out)
                except OSError: pass
                return v.get("reason") or "not confirmed after cut"
            if v.get("action") == "crop":          # a static mark inside the outer 15%: zoom in so the band is gone; still the clip's own 9:16 size
                if not watermark.zoom_crop(out, v["crop"]):
                    v["watermark"]["why"] = "zoom-crop failed"; v["action"] = "reject"; v["reason"] = "watermark"
                    try: os.remove(out)
                    except OSError: pass
                    return "watermark"
                v["cropped"] = True
            return True
        self.retrieval, chosen = R.match(beats, search, fetch_probe, embedder or R.ClipEmbedder(), threshold, log=log, pool=n, accept=accept, cap=watermark.CAP, exclude=exclude, deadline=deadline)
        self.pool = R.match.pool
        for b in beats:
            if b["beat"] not in chosen: log(f"No footage found for shot {b['beat'] + 1}: {b['target']}")
        return [{"scene": i, **{k: c.get(k) for k in ("source", "title", "author", "license", "url")}} for i, c in sorted(chosen.items())]

    def people_detector(self):
        from engine import reframe
        return reframe.detector()

    def cut(self, c, need, out):
        tmp = out + ".src"
        try:
            if c["source"] == "YouTube":
                dur = c.get("duration") or 60; start = max(3, min(dur * random.Random(c["id"]).uniform(.15, .6), dur - need - 2))
                r = subprocess.run(["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=1080][ext=mp4]/bv*[height<=1080]/b", "--download-sections", f"*{start:.1f}-{start + need + 1:.1f}",
                                    "--force-keyframes-at-cuts", "-o", tmp + ".%(ext)s", c["url"]], capture_output=True, text=True, timeout=300)
                got = [f for f in os.listdir(os.path.dirname(out)) if f.startswith(os.path.basename(tmp))]
                if r.returncode or not got:
                    print("youtube download failed:", r.stderr[-300:])
                    if "cookies" in r.stderr or "Sign in" in r.stderr: self.yt_blocked = True; print("YouTube is blocking this computer; skipping YouTube for the rest of this video")
                    return False
                src, ss = os.path.join(os.path.dirname(out), got[0]), 0
            elif (c.get("duration") or 0) > 60 and c["fetch"].startswith("http"):   # long file: pull only the wanted seconds from the URL, never the whole file
                d = c["duration"]; ss0 = window_start(d, need, c.get("best_t"))
                from engine import retrieval as R
                ff = R.ff
                src = tmp + ".seg.mp4"
                r, err = ff(["ffmpeg", "-y", "-loglevel", "error", *R.net(c["fetch"]), "-ss", f"{ss0:.2f}", "-i", c["fetch"], "-t", f"{need:.2f}", "-an",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", src], timeout=300)
                if r.returncode or not os.path.exists(src) or os.path.getsize(src) < 10000: print("footage cut failed:", err.strip()[-200:]); return False
                ss = 0
            else:
                with open(tmp, "wb") as fh: fh.write(_get(c["fetch"], timeout=180))
                src = tmp
                probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip()
                d = float(probe or 0); ss = window_start(d, need, c.get("best_t"))   # centred on the frame that scored best
            from engine import reframe
            c["reframe"] = reframe.reframe(src, out, need, self.people_detector(), start=ss, loop=True, wide=self.cfg["wide_subjects"])   # 9:16 around the people in the shot
            return True
        except Exception as e:
            print("footage cut failed:", e); return False
        finally:
            for f in os.listdir(os.path.dirname(out)):
                if f.startswith(os.path.basename(tmp)): os.remove(os.path.join(os.path.dirname(out), f))
