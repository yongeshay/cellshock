"""Studio footage grabber: runs on your own PC.

Every few minutes it checks GitHub for videos waiting on footage. For each shot it searches YouTube / Reddit / TikTok,
lets Gemini look at the thumbnails to pick the clip that matches the line, cuts a short silent vertical clip,
uploads it to the run's GitHub Release, then tells the engine to continue.

  python grabber.py          # keep running (checks every 5 minutes)
  python grabber.py --once   # one check, then exit (what the scheduled task uses)

Settings live in config.json next to this file (see config.example.json)."""
import base64, json, os, random, re, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
def load_config():
    """Reads config.json; if a quote or comma is missing, still finds the two keys by their shape."""
    raw = open(os.path.join(HERE, "config.json"), encoding="utf-8-sig").read()
    try: cfg = json.loads(raw)
    except ValueError: cfg = {}
    tok = re.search(r"github_pat_[A-Za-z0-9_]{20,}", raw); gem = re.search(r"AIza[0-9A-Za-z_\-]{20,}", raw)
    if tok and not str(cfg.get("github_token", "")).startswith("github_pat_"): cfg["github_token"] = tok.group(0)
    if gem and not str(cfg.get("gemini_key", "")).startswith("AIza"): cfg["gemini_key"] = gem.group(0)
    if not str(cfg.get("github_token", "")).startswith("github_"): raise SystemExit("config.json: no GitHub key found (it starts with github_pat_)")
    return cfg


CFG = load_config()
REPO = CFG.get("repo", "yongeshay/cellshock")
API = "https://api.github.com"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
DONE = os.path.join(HERE, "done.json")
LOG = os.path.join(HERE, "grabber.log")
# Channels and sources that trigger automatic copyright claims most often: never used.
BLOCK = re.compile(r"\b(cnn|bbc|nbc|cbs|abc news|fox|reuters|associated press|ap news|sky news|al jazeera|bloomberg|cnbc|msnbc|"
                   r"netflix|disney|hbo|warner|universal|paramount|sony pictures|nba|nfl|mlb|nhl|fifa|uefa|premier league|ufc|wwe|vevo|"
                   r"national geographic|nat geo|discovery|pbs|ted-ed|ted)\b", re.I)


TALKY = re.compile(r"\b(lecture|lesson|class|course|explained|explains|tour|review|reviewed|unboxing|interview|podcast|talk|webinar|tutorial|how to|vlog|reaction|news|update|q&a|keynote|presentation|seminar)\b", re.I)


def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


# ---------------- GitHub ----------------
def gh(method, url, data=None, raw=None, headers=None, timeout=120):
    h = {"Authorization": f"Bearer {CFG['github_token']}", "Accept": "application/vnd.github+json", "User-Agent": "cellshock-grabber", **(headers or {})}
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    if data is not None: h["Content-Type"] = "application/json"
    req = urllib.request.Request(url if url.startswith("http") else API + url, data=body, method=method, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        txt = r.read()
        return json.loads(txt) if txt and r.headers.get("Content-Type", "").startswith("application/json") else txt


def runs_waiting():
    out = []
    for item in gh("GET", f"/repos/{REPO}/contents/runs"):
        if item["type"] != "dir" or item["name"].startswith("_"): continue
        try:
            f = gh("GET", f"/repos/{REPO}/contents/runs/{item['name']}/run.json")
            run = json.loads(base64.b64decode(f["content"]))
        except Exception:
            continue
        pend = (((run.get("stages") or {}).get("render") or {}).get("output") or {}).get("pending") or {}
        job = (pend.get("jobs") or {}).get("footage")
        if job and job.get("grabber"): out.append((run, job))
    return out


def release(tag):
    try: return gh("GET", f"/repos/{REPO}/releases/tags/{tag}")
    except urllib.error.HTTPError as e:
        if e.code != 404: raise
        return gh("POST", f"/repos/{REPO}/releases", {"tag_name": tag, "name": tag, "body": "Media for this run (made by the Studio)."})


def upload(rel, path, name):
    for a in rel.get("assets", []):
        if a["name"] == name: gh("DELETE", f"/repos/{REPO}/releases/assets/{a['id']}")
    url = rel["upload_url"].split("{")[0] + "?name=" + urllib.parse.quote(name)
    ctype = "application/json" if name.endswith(".json") else "video/mp4"
    gh("POST", url, raw=open(path, "rb").read(), headers={"Content-Type": ctype}, timeout=600)


def nudge(run_id):
    gh("POST", f"/repos/{REPO}/actions/workflows/stage.yml/dispatches", {"ref": "main", "inputs": {"stage": "poll", "run_id": run_id, "params": "{}"}})


# ---------------- search ----------------
def fetch(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout).read()


def ytdlp(*args, timeout=300):
    return subprocess.run([sys.executable, "-m", "yt_dlp", *args], capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def s_youtube(q, n, opts):
    url = f"ytsearch{n * 2}:{q}"
    if opts.get("youtube_license") == "creative_commons":
        url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q, "sp": "EgIwAQ=="})
    r = ytdlp("--flat-playlist", "-J", "--playlist-end", str(n * 2), url, timeout=120)
    if r.returncode: log("youtube search failed:", r.stderr[-200:]); return []
    out = []
    for e in json.loads(r.stdout).get("entries", []):
        d = e.get("duration") or 0; who = e.get("channel") or e.get("uploader") or ""
        t = e.get("title", "")
        if not e.get("id") or d < 6 or d > 900 or BLOCK.search(who) or BLOCK.search(t) or TALKY.search(t): continue
        out.append({"id": "yt:" + e["id"], "source": "YouTube", "title": e.get("title", ""), "author": who, "url": f"https://www.youtube.com/watch?v={e['id']}",
                    "thumb": f"https://i.ytimg.com/vi/{e['id']}/hqdefault.jpg", "duration": d})
    return out[:n]


def s_reddit(q, n, opts):
    try: data = json.loads(fetch("https://www.reddit.com/search.json?" + urllib.parse.urlencode({"q": q, "type": "link", "sort": "relevance", "limit": 40, "t": "all"})))
    except Exception as e: log("reddit search failed:", e); return []
    out = []
    for c in data.get("data", {}).get("children", []):
        p = c["data"]
        if not p.get("is_video") or p.get("over_18"): continue
        d = ((p.get("media") or {}).get("reddit_video") or {}).get("duration") or 0
        thumb = html_unescape((((p.get("preview") or {}).get("images") or [{}])[0].get("source") or {}).get("url", "")) or p.get("thumbnail")
        if d < 3 or not thumb or not thumb.startswith("http"): continue
        out.append({"id": "rd:" + p["id"], "source": "Reddit", "title": p.get("title", ""), "author": "u/" + p.get("author", ""), "url": "https://www.reddit.com" + p["permalink"],
                    "thumb": thumb, "duration": d})
    return out[:n]


def s_tiktok(q, n, opts):
    tag = re.sub(r"[^a-z0-9]", "", q.lower().split()[-1]) if q.split() else ""
    if not tag: return []
    r = ytdlp("--flat-playlist", "-J", "--playlist-end", str(n), f"https://www.tiktok.com/tag/{tag}", timeout=120)
    if r.returncode: return []
    out = []
    for e in json.loads(r.stdout).get("entries", []):
        if not e.get("url"): continue
        thumbs = e.get("thumbnails") or []
        out.append({"id": "tt:" + str(e.get("id")), "source": "TikTok", "title": e.get("title") or e.get("description", "")[:80], "author": e.get("uploader") or "",
                    "url": e["url"], "thumb": thumbs[-1]["url"] if thumbs else None, "duration": e.get("duration") or 15})
    return [c for c in out if c["thumb"]][:n]


def html_unescape(s): return (s or "").replace("&amp;", "&")


# ---------------- pick with Gemini ----------------
def gemini_pick(line, query, cands):
    key = CFG.get("gemini_key")
    imgs = []
    for c in cands:
        try: imgs.append(fetch(c["thumb"], 20))
        except Exception: imgs.append(None)
    ok = [k for k, b in enumerate(imgs) if b]
    if not key or len(ok) < 2: return ok[0] if ok else 0
    parts = [{"text": f'Narration line: "{line}". Wanted shot: {query}. These are thumbnails of candidate video clips, numbered 0 to {len(ok) - 1}. '
                      'Pick the one that best works as real background footage for this line. Reject: burned-in text or captions, logos, watermarks, '
                      'TV news graphics, a person talking to camera, cartoons. Reply JSON {"best": <number>, "usable": true|false}.'}]
    for j, k in enumerate(ok):
        parts += [{"text": f"Image {j}:"}, {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(imgs[k]).decode()}}]
    for model in CFG.get("gemini_models", ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]):
        try:
            body = json.dumps({"contents": [{"parts": parts}], "generationConfig": {"maxOutputTokens": 6000, "responseMimeType": "application/json"}}).encode()
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}", data=body, headers={"content-type": "application/json"}), timeout=90))
            txt = "".join(p.get("text", "") for p in r["candidates"][0]["content"].get("parts", []) if not p.get("thought"))
            j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
            if j.get("usable") is False: return -1
            return ok[int(j["best"])] if 0 <= int(j["best"]) < len(ok) else ok[0]
        except urllib.error.HTTPError as e:
            if e.code in (404, 429, 503): time.sleep(3); continue
            log("gemini error", e.code); break
        except Exception as e:
            log("gemini pick failed:", e); break
    return ok[0]


def gemini_frame_ok(path, line, query):
    """Look at two real frames of the cut clip and score it. Anything with visible text/watermarks, a person posing
    or talking, a screen of words, or an unrelated subject scores low and is rejected."""
    key = CFG.get("gemini_key")
    if not key: return True
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip() or "2"
    imgs = []
    for frac in (0.2, 0.8):
        jpg = f"{path}.{int(frac * 10)}.jpg"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{float(d) * frac:.2f}", "-i", path, "-frames:v", "1", "-vf", "scale=432:-2", jpg], capture_output=True)
        if os.path.exists(jpg): imgs.append(open(jpg, "rb").read()); os.remove(jpg)
    if not imgs: return True
    q = (f'Two frames from a clip that will play behind the narration line "{line}" (wanted shot: {query}). Be strict. '
         'Score 0-10 how good it is as clean background footage for that line. Score 0-3 if EITHER frame shows ANY of: visible text, letters or numbers '
         'anywhere (titles, captions, slides, labels, screens of words, watermarks, channel names, timestamps, stock-site marks); a person posing, '
         'talking, presenting or looking at the camera; a product ad; an office, desk, keyboard or empty room; a cartoon; or a subject unrelated to the line. '
         'Reply JSON {"score": <0-10>, "why": "few words"}.')
    parts = [{"text": q}] + [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in imgs]
    for model in CFG.get("gemini_models", ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]):
        try:
            body = json.dumps({"contents": [{"parts": parts}], "generationConfig": {"maxOutputTokens": 6000, "responseMimeType": "application/json"}}).encode()
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}", data=body, headers={"content-type": "application/json"}), timeout=90))
            txt = "".join(p.get("text", "") for p in r["candidates"][0]["content"].get("parts", []) if not p.get("thought"))
            j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0)); sc = float(j.get("score", 0))
            log(f"    frame score {sc:g} ({j.get('why', '')})")
            return sc >= float(CFG.get("min_score", 7))
        except urllib.error.HTTPError as e:
            log("    frame check error", e.code, model); time.sleep(3); continue
        except Exception as e:
            log("    frame check unreadable from", model, repr(e)[:80]); continue
    log("    frame check unavailable; rejecting to be safe"); return False


# ---------------- cut ----------------
def cut(c, seconds, out, tmpdir, attempt=0):
    d = c.get("duration") or 30
    start = 0.0 if d <= seconds + 1 else max(1.0, min(d * random.Random(f"{c['id']}{attempt}").uniform(.1, .8), d - seconds - 1))
    stem = os.path.join(tmpdir, "src")
    r = ytdlp("-q", "--no-warnings", "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*/b", "--download-sections", f"*{start:.1f}-{start + seconds + 1:.1f}",
              "--force-keyframes-at-cuts", "-o", stem + ".%(ext)s", c["url"], timeout=600)
    got = [f for f in os.listdir(tmpdir) if f.startswith("src")]
    if r.returncode or not got: log("download failed:", c["url"], r.stderr[-200:]); return False
    src = os.path.join(tmpdir, got[0])
    vf = "scale=-2:'min(1080,ih)',setsar=1"   # keep the whole frame and its frame rate: the engine reframes to 9:16 around the people
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", src, "-t", f"{seconds:.2f}", "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    for f in got: os.remove(os.path.join(tmpdir, f))
    if p.returncode: log("ffmpeg failed:", p.stderr[-200:]); return False
    return True


# ---------------- main ----------------
SEARCH = {"youtube": s_youtube, "reddit": s_reddit, "tiktok": s_tiktok}


def handle(run, job):
    rid = run["id"]; opts = job.get("options", {}); n = int(opts.get("candidates", 5)); maxc = float(opts.get("max_clip", 4))
    sources = [s.strip() for s in str(opts.get("sources", "youtube, reddit, tiktok")).split(",") if s.strip() in SEARCH]
    log(f"{rid}: {len(job['shots'])} shots from {', '.join(sources)}")
    tmp = tempfile.mkdtemp(prefix="cellshock-"); rel = release(rid); used, per_video, clips, credits = set(), {}, [], []
    try:
        for shot in job["shots"]:
            words = [w for w in re.findall(r"[A-Za-z]+", shot["query"]) if len(w) > 3]
            queries = list(dict.fromkeys([shot["query"]] + list(shot.get("alts") or []) + ([" ".join(words[-2:])] if len(words) > 1 else [])))
            seconds = min(float(shot.get("seconds", 3)), maxc + 2.5)
            done = False
            for q in queries:
                cands = []
                for src in sources:
                    try: cands += [c for c in SEARCH[src](q, n, opts) if c["id"] not in used and per_video.get(c["url"], 0) < 3]
                    except Exception as e: log(src, "error:", e)
                    if len(cands) >= n: break
                cands = cands[:n]
                if not cands: continue
                k = gemini_pick(shot["text"], q, cands)
                if k < 0: continue
                tries = [(c, a) for c in [cands[k]] + [x for j, x in enumerate(cands) if j != k][:4] for a in range(2 if (c.get("duration") or 0) > 20 else 1)]
                for c, a in tries:
                    out = os.path.join(tmp, f"clip-grab-{shot['scene']:02d}.mp4")
                    if cut(c, seconds, out, tmp, a) and gemini_frame_ok(out, shot["text"], q):
                        upload(rel, out, os.path.basename(out)); os.remove(out)
                        used.add(c["id"]); per_video[c["url"]] = per_video.get(c["url"], 0) + 1
                        clips.append({"scene": shot["scene"], "file": os.path.basename(out)})
                        credits.append({"scene": shot["scene"], "source": c["source"], "title": c["title"][:100], "author": c["author"], "license": "used with credit", "url": c["url"]})
                        log(f"  shot {shot['scene']}: {c['source']} — {c['title'][:60]}"); done = True; break
                if done: break
            if not done: log(f"  shot {shot['scene']}: nothing usable for '{shot['query']}'")
        info = os.path.join(tmp, "footage.json")
        json.dump({"job": job["job"], "clips": clips, "credits": credits, "made": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(info, "w"))
        upload(rel, info, "footage.json"); nudge(rid)
        log(f"{rid}: uploaded {len(clips)}/{len(job['shots'])} clips; engine nudged")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check():
    done = json.load(open(DONE)) if os.path.exists(DONE) else []
    for run, job in runs_waiting():
        if job["job"] in done: continue
        try:
            handle(run, job); done.append(job["job"]); json.dump(done[-200:], open(DONE, "w"))
        except Exception as e:
            log(run["id"], "failed:", repr(e))


if __name__ == "__main__":
    if "--update" in sys.argv or "--once" in sys.argv:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp"], capture_output=True)   # sites change often
    if "--once" in sys.argv:
        check()
    else:
        while True:
            try: check()
            except Exception as e: log("check failed:", repr(e))
            time.sleep(300)
