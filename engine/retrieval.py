"""Clip retrieval by looking, not by trusting descriptions.

Every beat (scene) has a `target`: up to 12 plain words naming what the camera should see. For each beat we gather a
pool of candidate clips, throw out ones that are too short or do not move, embed the target text and 4 frames of each
candidate (20/40/60/80% of its length) with CLIP, score a clip by its best frame, and keep the best-scoring clip that no other
beat has used. Only a clip scoring at or above the threshold is ever cut or shown to the vision model: the best one is cut to 9:16 and the vision
model looks at 3 frames of the CUT file (engine/confirm.py check_clip: subject and watermark in one image call). A beat with no clip at the threshold
gets one retry with a wider query; if still none, the beat has no footage and is marked `weak` ("no clip at threshold") and QA shows a warning.
Every candidate's score (and its vision result) is written to the run record under `retrieval[beat]`.

  python -m engine.pipeline calibrate     # scores the hand-matched pairs in calibration/pairs.json, prints the
                                          # distribution and writes runs/_calibration.json (default threshold = p10)
"""
import io, json, math, os, re, subprocess, sys, tempfile, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = os.path.join(ROOT, "calibration", "pairs.json")
CALIBRATION = os.path.join(ROOT, "runs", "_calibration.json")
MAX_WORDS, POOL, MIN_SECONDS = 12, 12, 1.2
CONFIRM_MIN = 0.6   # vision confirmation line (engine/confirm.py CONFIRM)
MOTION_PCT, THRESHOLD_PCT = 20, 10

# ---------------------------------------------------------------- targets
FILLER = {"a", "an", "the", "of", "our", "your", "this", "that", "very", "really", "some"}


def clean_target(text, brand_words=()):
    """A target is at most 12 words, lower case, no punctuation and no brand words."""
    drop = {w.lower() for b in brand_words for w in re.findall(r"[A-Za-z0-9']+", str(b))}
    words = [w for w in re.findall(r"[A-Za-z0-9'-]+", str(text or "").lower()) if w not in drop]
    if len(words) > MAX_WORDS: words = [w for w in words if w not in FILLER]
    return " ".join(words[:MAX_WORDS])


def derive_target(scene, brand_words=()):
    """Migration for scenes written before `target` existed: take the old on-screen description."""
    shot = scene.get("shot") or {}
    for src in (scene.get("target"), scene.get("screen"), shot.get("query"), scene.get("art"), scene.get("text")):
        t = clean_target(src, brand_words)
        if t: return t
    return ""


def ensure_targets(scenes, brand_words=()):
    for s in scenes: s["target"] = derive_target(s, brand_words)
    return scenes


def _forms(w):
    """A word with its simple plural/singular variants (turbine/turbines, glass/glasses)."""
    f = {w, w + "s", w + "es"}
    if w.endswith("es") and len(w) > 3: f.add(w[:-2])
    if w.endswith("s") and len(w) > 2: f.add(w[:-1])
    return f


def subject_ok(target, subject):
    """True when every word of the subject is a word of the target (a trailing s/es difference is allowed). No subject is a failure."""
    sw = re.findall(r"[a-z0-9'-]+", str(subject or "").lower()); tw = set(re.findall(r"[a-z0-9'-]+", str(target or "").lower()))
    return bool(sw) and all(_forms(w) & tw for w in sw)


def _subject_from_query(scene):
    """Heuristic for a scene with no subject: the last word of its shot query (queries end on the thing the camera sees: "ocean waves"),
    else the last word of the target."""
    q = re.findall(r"[a-z0-9'-]+", str((scene.get("shot") or {}).get("query") or scene.get("target") or "").lower())
    return q[-1] if q else ""


def validate_targets(scenes, brand_words=(), regenerate=None, log=print):
    """Every scene's target must contain its `subject` (the one noun the camera must show). Scenes that fail are sent, in one batch, to
    regenerate(failing) -> {index: {"subject", "target"}} up to 2 times; what still fails gets the subject put at the start of the target.
    A scene with no subject: regenerate supplies both; without regenerate the subject is the last word of its shot query.
    Changes scenes in place; returns [{"beat", "before", "after", "how", "subject"}] (beat counts from 0) and logs each one."""
    todo = [i for i, s in enumerate(scenes) if s.get("target") or (s.get("shot") or {}).get("query")]
    before = {i: (scenes[i].get("target") or "", (scenes[i].get("subject") or "").strip().lower()) for i in todo}
    how = {}
    for i in todo: scenes[i]["subject"] = before[i][1]
    failing = lambda: [i for i in todo if not subject_ok(scenes[i].get("target"), scenes[i].get("subject"))]
    for _ in range(2):
        bad = failing()
        if not bad or regenerate is None: break
        ask = [{"beat": i, "text": scenes[i].get("text", ""), "query": (scenes[i].get("shot") or {}).get("query", ""), "target": scenes[i].get("target") or "",
                "subject": scenes[i].get("subject") or ""} for i in bad]
        try: got = regenerate(ask) or {}
        except (Exception, SystemExit) as e: log(f"Could not rewrite targets: {str(e)[:120]}"); got = {}
        for i in bad:
            r = got.get(i) or got.get(str(i)) or {}
            sub = str(r.get("subject") or scenes[i].get("subject") or "").strip().lower(); tg = clean_target(r.get("target") or "", brand_words)
            if tg: scenes[i]["target"] = tg
            if sub: scenes[i]["subject"] = sub
            if tg or sub: how[i] = "regenerated"
    for i in failing():
        s = scenes[i]
        if not s.get("subject"): s["subject"] = _subject_from_query(s); how[i] = "subject from shot query, then prefixed"
        else: how[i] = "subject prefixed"
        if not subject_ok(s.get("target"), s["subject"]): s["target"] = clean_target(f"{s['subject']} {s.get('target') or ''}", brand_words)
        if not subject_ok(s["target"], s["subject"]): s["target"] = clean_target(s["subject"], brand_words) or s["target"]   # subject was a brand word or too long
    out = []
    for i in todo:
        if scenes[i].get("target") != before[i][0] or scenes[i].get("subject") != before[i][1]:
            out.append({"beat": i, "before": before[i][0], "after": scenes[i].get("target"), "how": how.get(i, "subject set"), "subject": scenes[i].get("subject")})
            log(f"Shot {i + 1}: target checked ({out[-1]['how']}; subject \"{scenes[i].get('subject')}\"): \"{before[i][0]}\" -> \"{scenes[i].get('target')}\"")
    return out


# ---------------------------------------------------------------- pure scoring logic
def percentile(values, p):
    """Linear-interpolated percentile (same as numpy's default)."""
    v = sorted(values)
    if not v: return None
    k = (len(v) - 1) * p / 100.0; lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def motion_floor(pool):
    """The 20th percentile of mean frame-difference over the whole candidate pool."""
    m = [c["motion"] for c in pool if c.get("motion") is not None]
    return percentile(m, MOTION_PCT) if m else None


def hard_reject(c, floor):
    """Reason a candidate is thrown out before scoring, or None."""
    if c.get("duration") is not None and c["duration"] < MIN_SECONDS: return "short"
    if floor is not None and c.get("motion") is not None and c["motion"] < floor: return "static"
    if c.get("frame") is None and c.get("vec") is None: return "unreadable"
    return None


def frame_motion(frames):
    """Mean absolute difference between consecutive frames (0-1). `frames` are PIL images."""
    small = [f.convert("L").resize((64, 64)).tobytes() for f in frames]
    if len(small) < 2: return None
    d = [sum(abs(a - b) for a, b in zip(x, y)) / (len(x) * 255.0) for x, y in zip(small, small[1:])]
    return sum(d) / len(d)


SYNONYMS = {"scientist": "researcher", "researcher": "scientist", "lab": "laboratory", "laboratory": "lab", "doctor": "physician", "cells": "microscopy",
            "microscope": "microscopy", "pill": "tablet", "pills": "tablets", "tablet": "pill", "sea": "ocean", "ocean": "sea", "car": "automobile",
            "train": "locomotive", "locomotive": "train", "plane": "aircraft", "aircraft": "airplane", "bee": "honeybee", "forest": "woodland",
            "river": "stream", "stream": "river", "rocket": "spacecraft", "dog": "puppy", "cat": "kitten", "bird": "songbird", "city": "street",
            "snake": "serpent", "hospital": "clinic", "robot": "machine", "fish": "aquarium", "snow": "winter", "rain": "storm", "fire": "flames",
            "mouse": "rodent", "mice": "rodent", "brain": "mri", "dna": "helix", "virus": "microscopy", "bacteria": "microscopy", "tooth": "dental", "teeth": "dental"}
STOP = FILLER | {"on", "in", "at", "with", "and", "over", "under", "into", "from", "to", "by", "its", "is", "are", "up", "close", "view", "through", "while", "for"}


def expand_query(target, tried=()):
    """One wider search for a beat that scored low: keep the two or three main words and swap in synonyms."""
    words = [w for w in target.split() if w not in STOP]
    swapped = [SYNONYMS.get(w, w) for w in words]
    for q in (" ".join(swapped[:3]), " ".join(words[:2]), " ".join(swapped[:2]), words[0] if words else ""):
        if q and q not in tried: return q
    return ""


def rank(cands):
    """Scored, not rejected, best first."""
    return sorted([c for c in cands if not c.get("rejected") and c.get("score") is not None], key=lambda c: -c["score"])


def choose(cands, used):
    """Best candidate that no earlier beat has taken."""
    return next((c for c in rank(cands) if c["id"] not in used), None)


def passes(score, threshold): return score is not None and (threshold is None or score >= threshold)


def record(target, query, retry_query, threshold, cands, chosen, model):
    scored = [c["score"] for c in cands if c.get("score") is not None]
    return {"target": target, "query": query, "retry_query": retry_query, "threshold": threshold, "model": model,
            "chosen": chosen["id"] if chosen else None, "score": round(chosen["score"], 4) if chosen else None, "best_score": round(max(scored), 4) if scored else None,
            "weak": not (chosen and passes(chosen["score"], threshold)),
            "candidates": [{"id": c["id"], "source": c.get("source"), "title": (c.get("title") or "")[:80], "url": c.get("url"),
                            "duration": None if c.get("duration") is None else round(c["duration"], 2),
                            "motion": None if c.get("motion") is None else round(c["motion"], 5),
                            "score": None if c.get("score") is None else round(c["score"], 4), "rejected": c.get("rejected"),
                            "query": c.get("query"), **({"error": c["error"]} if c.get("error") else {}), **({"frame_from": c["frame_from"]} if c.get("frame_from") else {}),
                            **({"reframe": c["reframe"]} if c.get("reframe") else {}),
                            **({"scores": c["scores"], "best_t": c.get("best_t")} if c.get("scores") else {}),
                            **({"vision": c["vision"]} if c.get("vision") else {})} for c in cands]}


def summary(retrieval):
    """Numbers for QA and the log."""
    beats = sorted(retrieval, key=int); weak = [b for b in beats if retrieval[b]["weak"]]
    ids = [retrieval[b]["chosen"] for b in beats if retrieval[b]["chosen"]]
    return {"beats": len(beats), "above": len(beats) - len(weak), "weak": weak, "reused": len(ids) - len(set(ids)),
            "share": round((len(beats) - len(weak)) / len(beats), 3) if beats else 1.0}


def qa_check(retrieval):
    """QA line for the footage match. Weak beats are a warning, listed one by one."""
    if not retrieval: return None
    s = summary(retrieval)
    if s["reused"]: return {"name": "Footage match", "level": "warning", "pass": False, "detail": f"{s['reused']} clip(s) used more than once"}
    if not s["weak"]:
        return {"name": "Footage match", "pass": True, "detail": f"All {s['beats']} clips match their shot (score at or above the threshold); no clip used twice"}
    def why(r):
        if r.get("weak_reason") in ("watermark cap", "quality cap"): return "has no footage (3 clips rejected in a row)"
        if r.get("weak_reason") == "no clip at threshold": return f"has no footage (no clip at threshold: best scored {r.get('best_score')}, needs {r['threshold']})"
        if r.get("weak_reason") == "no clip passed the check": return "has no footage (no clip at the threshold passed the vision check)"
        if r.get("weak_reason") == "time budget": return "has no footage (the time budget ran out before a clip was found)"
        return f"scored {r['score']} (needs {r['threshold']})"
    parts = [f"beat {int(b) + 1} \"{retrieval[b]['target']}\" " + why(retrieval[b]) for b in s["weak"]]
    return {"name": "Footage match", "level": "warning", "pass": False, "weak": [int(b) for b in s["weak"]],
            "detail": f"{s['above']} of {s['beats']} clips match their shot. Weak: " + "; ".join(parts)}


# ---------------------------------------------------------------- threshold
def calibrated():
    try: return json.load(open(CALIBRATION))
    except (OSError, ValueError): return None


def threshold_for(profile, model):
    """Per-profile `clip_threshold` if set; else, for the calibrated model, the file's hand-set `threshold` if it has one, else its p10 `default`;
    else None (nothing is marked weak)."""
    t = (profile or {}).get("clip_threshold")
    if t is not None: return float(t)
    cal = calibrated()
    if cal and cal.get("model") == model: return cal["threshold"] if cal.get("threshold") is not None else cal.get("default")
    return None


# ---------------------------------------------------------------- embedding
class ClipEmbedder:
    """open_clip ViT-B/32 (LAION-2B weights, kept in the models cache); SigLIP (transformers) if open_clip cannot be
    loaded. All packages are pinned in requirements.txt. Vectors are plain lists."""
    WEIGHTS, TAG = "vit_b_32-laion2b_e16-af8dbd0c.pth", "laion2b_e16"

    def __init__(self):
        self.name = None
        from engine import models
        try:
            import open_clip, torch
            self.torch = torch
            self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained=models.path(self.WEIGHTS))
            self.tok = open_clip.get_tokenizer("ViT-B-32"); self.model.eval(); self.name = f"open_clip:ViT-B-32/{self.TAG}"; self.kind = "open_clip"
        except Exception as e:
            print("open_clip unavailable, trying SigLIP:", str(e)[:200])
            import transformers, torch
            self.torch = torch; cache = os.path.join(models.CACHE, "siglip")
            self.model = transformers.AutoModel.from_pretrained("google/siglip-base-patch16-224", cache_dir=cache).eval()
            self.proc = transformers.AutoProcessor.from_pretrained("google/siglip-base-patch16-224", cache_dir=cache)
            self.name = "siglip:base-patch16-224"; self.kind = "siglip"

    def texts(self, items):
        t = self.torch
        with t.no_grad():
            if self.kind == "open_clip": v = self.model.encode_text(self.tok([f"a photo of {x}" for x in items]))
            else: v = self.model.get_text_features(**self.proc(text=list(items), padding="max_length", return_tensors="pt"))
        return [x.tolist() for x in v]

    def images(self, frames):
        t = self.torch; out = []
        with t.no_grad():
            for k in range(0, len(frames), 16):
                part = [f.convert("RGB") for f in frames[k:k + 16]]
                if self.kind == "open_clip": v = self.model.encode_image(t.stack([self.pre(f) for f in part]))
                else: v = self.model.get_image_features(**self.proc(images=part, return_tensors="pt"))
                out += [x.tolist() for x in v]
        return out


# ---------------------------------------------------------------- media probing
UA = "Studio/1.0 (footage research; github.com/yongeshay/cellshock)"


BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
REFERERS = {"pixabay.com": "https://pixabay.com/", "mixkit.co": "https://mixkit.co/"}   # hosts (and their subdomains) whose CDN wants a Referer


def referer_for(url):
    host = urlparse(str(url)).netloc.lower().split(":")[0]
    for h, ref in REFERERS.items():
        if host == h or host.endswith("." + h): return ref
    return None


def net(src):
    """ffmpeg/ffprobe input options for a remote file: a normal browser User-Agent on every read, and a Referer for hosts whose CDN checks it (Pixabay, Mixkit)."""
    if not str(src).startswith("http"): return []
    ref = referer_for(src)
    return ["-user_agent", BROWSER_UA] + (["-headers", f"Referer: {ref}\r\n"] if ref else [])


def web_headers(url, extra=None):
    """Request headers for a urllib download: browser User-Agent and Referer for the hosts above, the identifiable Studio UA elsewhere."""
    ref = referer_for(url)
    return {**({"User-Agent": BROWSER_UA, **({"Referer": ref} if ref else {})} if ref else {"User-Agent": UA}), **(extra or {})}


class RateLimiter:
    """At most `per_second` remote reads per second for each host, shared by all threads. wait(host) reserves the next free slot under a lock
    (slots at least 1/per_second apart, and never more than per_second inside any one second), then sleeps outside the lock until the slot comes."""
    def __init__(self, per_second=4, clock=None, sleep=None):
        self.n, self.clock, self.sleep, self.lock, self.hosts = per_second, clock or time.monotonic, sleep, threading.Lock(), {}

    def wait(self, host):
        with self.lock:
            t = self.clock(); h = self.hosts.setdefault(host, deque(maxlen=self.n))
            if h: t = max(t, h[-1] + 1.0 / self.n)
            if len(h) == self.n: t = max(t, h[0] + 1.0)
            h.append(t); delay = t - self.clock()
        if delay > 0: (self.sleep or time.sleep)(delay)


def _host(cmd):
    for a in cmd:
        if str(a).startswith("http"): return urlparse(str(a)).netloc.lower()
    return ""


def ff(cmd, timeout=120, tries=3, text=True):
    """Run ffmpeg/ffprobe. A busy server (HTTP 429/503) is waited out and tried again; remote reads are rate limited per host (RATE a second, all threads together)."""
    host = _host(cmd); remote = bool(host)
    for k in range(tries):
        if remote: LIMITER.wait(host)
        r = subprocess.run(cmd, capture_output=True, text=text, timeout=timeout)
        err = r.stderr if text else r.stderr.decode("utf-8", "ignore")
        busy = remote and re.search(r"\b(429|503)\b", err or "")
        with STRIKE_LOCK:
            if not busy: STRIKES[0] = 0; return r, err
            if k == tries - 1 or STRIKES[0] >= 3: STRIKES[0] += 1; return r, err   # the server keeps refusing: stop waiting on every clip
        time.sleep(BACKOFF * (k + 1))


RATE, BACKOFF, STRIKES, STRIKE_LOCK = 4, 20, [0], threading.Lock()
LIMITER = RateLimiter(RATE)
PROBE_WORKERS = 6
SPREAD = (0.2, 0.4, 0.6, 0.8)   # where in a clip CLIP looks
ERRORS = []   # the first few probe errors of a run, for the log


def _err(err): return (err or "").strip()[-200:]


def probe(src, duration=None, timeout=90, tries=3):
    """Duration, middle frame and motion of a video file or URL, reading only about one second around the middle; plus "spread":
    [(t, frame)], single frames at 20/40/60/80% of the duration for CLIP (a clip under 2 s, or one that cannot be read there, uses the middle frame only)."""
    from PIL import Image
    if duration is None:
        r, err = ff(["ffprobe", "-v", "error", *net(src), "-show_entries", "format=duration", "-of", "csv=p=0", src], timeout, tries)
        try: duration = float(r.stdout.strip())
        except ValueError:
            e = _err(err) or "ffprobe returned no duration"; ERRORS.append(e); return {"duration": None, "frame": None, "motion": None, "error": e}
    with tempfile.TemporaryDirectory() as d:
        mid = max(0.0, duration / 2 - 0.4)
        r, err = ff(["ffmpeg", "-y", "-loglevel", "error", *net(src), "-ss", f"{mid:.2f}", "-i", src, "-t", "1", "-vf", "fps=5,scale=320:-2", "-frames:v", "5",
                     f"{d}/f%02d.jpg"], timeout, tries)
        frames = [Image.open(os.path.join(d, f)).copy() for f in sorted(os.listdir(d))]
    if not frames:
        e = _err(err) or "ffmpeg produced no frames"; ERRORS.append(e); return {"duration": duration, "frame": None, "motion": None, "error": e}
    spread = []
    for k in SPREAD if duration >= 2 else ():
        t = duration * k
        r, err = ff(["ffmpeg", "-loglevel", "error", *net(src), "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1", "-vf", "scale=320:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                    timeout, tries, text=False)
        if not r.returncode and r.stdout: spread.append((round(t, 2), Image.open(io.BytesIO(r.stdout)).convert("RGB")))
    return {"duration": duration, "frame": frames[len(frames) // 2], "motion": frame_motion(frames), "spread": spread or [(round(duration / 2, 2), frames[len(frames) // 2])],
            "frames": [frames[0], frames[len(frames) // 2], frames[-1]]}                  # 3 frames for the watermark check


def frames_at(src, times, timeout=90, tries=2):
    """One frame at each time (seconds) of a video file or URL; [] if any of them cannot be read."""
    from PIL import Image
    out = []
    for t in times:
        r, err = ff(["ffmpeg", "-loglevel", "error", *net(src), "-ss", f"{max(0.0, t):.2f}", "-i", src, "-frames:v", "1", "-vf", "scale=512:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                    timeout, tries, text=False)
        if r.returncode or not r.stdout: return []
        out.append(Image.open(io.BytesIO(r.stdout)).convert("RGB"))
    return out


def image_from_bytes(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).convert("RGB")


# ---------------------------------------------------------------- the matching loop (used by footage providers)
def match(beats, search, fetch_probe, embedder, threshold, log=print, pool=POOL, accept=None, cap=3, exclude=(), deadline=None):
    """beats: [{"beat": i, "target": str, "query": str, "alts": [str]}]
    search(query, n, beat) -> [{id, ...}] candidates; fetch_probe(candidate) -> {"duration", "frame", "motion"}.
    Each candidate is scored by its best of up to 4 spread frames. Only a candidate scoring at or above `threshold` is ever tried: a lower one is never
    cut and never sent to the vision model, so a beat with none gets no footage (weak, weak_reason "no clip at threshold") after one wider-query retry.
    accept(beat, candidate) is called on the best candidate (download, cut, and have the vision model look at the CUT clip, storing its result as
    candidate["vision"]): True keeps it, False means it could not be cut (the next best is tried, no streak), a string rejects it ("not confirmed after cut" or
    "watermark"; the next best is tried). Every string rejection counts toward one streak: after `cap` in a row for one beat the search stops: the beat gets no
    clip and is marked weak ("watermark cap" when all were watermarks, else "quality cap"); an accepted clip resets the streak. One log line says why for each reject.
    exclude: clip ids that other beats already hold (a beat re-run on its own; see engine/beats.py): never chosen.
    deadline: time.monotonic() value after which nothing new is searched or probed (the synonym retry included); what was scored is still cut and checked, and a beat with
    nothing usable is weak with weak_reason "time budget".
    Returns {beat: record}, {beat: chosen candidate}."""
    def over(): return deadline is not None and time.monotonic() >= deadline
    short = {}                                                            # beats whose gathering the time budget cut short

    def gather(b, queries, have):
        """Searches serially (cheap), probes in a thread pool; the candidates keep the order the serial version gave them. Past the deadline nothing new is searched or probed."""
        picked, futs = [], []
        def probe_one(c):
            if over(): return None
            try: c.update(fetch_probe(c))
            except Exception as e: print("probe failed:", c["id"], str(e)[:120]); c.update({"duration": None, "frame": None, "motion": None, "error": f"probe raised: {e}"[-200:]})
            return c
        with ThreadPoolExecutor(max_workers=PROBE_WORKERS) as ex:
            for q in queries:
                if len(have) + len(picked) >= pool: break
                if over(): short[b["beat"]] = True; break
                try: found = search(q, pool, b)
                except Exception as e: print(f"search failed for '{q}': {e}"); found = []
                for c in found:
                    if c["id"] in {x["id"] for x in have + picked} or len(have) + len(picked) >= pool: continue
                    c = dict(c, query=q); picked.append(c); futs.append(ex.submit(probe_one, c))
            got = [f.result() for f in futs]
        if any(c is None for c in got): short[b["beat"]] = True
        return [c for c in got if c is not None]

    def score(cands, tvec, floor):
        todo = []
        for c in cands:
            if "rejected" in c: continue
            c["rejected"] = hard_reject(c, floor)
            if not c["rejected"]: todo.append(c)
        shots = [[(None, c["frame"])] if not c.get("spread") else c["spread"] for c in todo]
        vecs = embedder.images([f for sp in shots for _, f in sp]) if todo else []          # one call for the whole pool
        k = 0
        for c, sp in zip(todo, shots):
            vs = vecs[k:k + len(sp)]; k += len(sp); sims = [cosine(tvec, v) for v in vs]; top = max(range(len(sims)), key=sims.__getitem__)
            c["vecs"] = vs; c["vec_ts"] = [t for t, _ in sp]; c["vec"] = vs[top]; c["score"] = sims[top]; c["scores"] = [round(x, 4) for x in sims]; c["best_t"] = sp[top][0]

    tvecs = embedder.texts([b["target"] for b in beats])                 # each target embedded once
    pools = {b["beat"]: gather(b, list(dict.fromkeys([b["query"]] + list(b.get("alts") or []))), []) for b in beats}
    floor = motion_floor([c for p in pools.values() for c in p])         # from the whole candidate pool
    unreadable = [c for p in pools.values() for c in p if c.get("frame") is None]
    if unreadable:
        by = {}
        for c in unreadable: by[c.get("source") or "?"] = by.get(c.get("source") or "?", 0) + 1
        first = next((c["error"] for c in unreadable if c.get("error")), ERRORS[0] if ERRORS else None)
        log(f"{len(unreadable)} unreadable ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))})" + (f"; e.g. {first}" if first else ""))
    for n in sorted(short): log(f"Shot {n + 1}: the time budget ran out while gathering; going on with the {len(pools[n])} candidates already looked at")
    log(f"Looked at {sum(len(p) for p in pools.values())} candidate clips for {len(beats)} shots" + (f"; motion floor {floor:.4f}" if floor is not None else ""))
    def clean_best(b, cands):
        if streak[b["beat"]] >= cap: return None                          # capped: stop looking for this beat
        best = choose(cands, used)
        return best if best and passes(best["score"], threshold) else None   # under the threshold: never cut, never sent to the model

    used, records, chosen, saved, streak = set(exclude), {}, {}, {}, {b["beat"]: 0 for b in beats}
    kinds = {b["beat"]: [] for b in beats}                                # what the rejections in the current streak were
    for b, tvec in zip(beats, tvecs):
        n = b["beat"]; cands = pools[n]; score(cands, tvec, floor); retry = None
        if not clean_best(b, cands) and streak[n] < cap:                  # nothing at the threshold: one retry with a wider query
            retry = expand_query(b["target"], tried={c.get("query") for c in cands} | {b["query"]})
            if retry and over(): short[n] = True; retry = None
            if retry:
                more = gather(b, [retry], []); more = [c for c in more if c["id"] not in {x["id"] for x in cands}]
                score(more, tvec, floor); cands += more
        while True:
            best = clean_best(b, cands)
            if not best or accept is None: break
            ok = accept(b, best)
            if ok is True or (ok and not isinstance(ok, str)): break
            if isinstance(ok, str):                                       # rejected after the cut: "not confirmed after cut" or "watermark"
                v = best.get("vision") or {}; wm = v.get("watermark") or {}; name = (best.get("title") or best["id"])[:60]
                best["rejected"] = ok; streak[n] += 1; kinds[n].append("watermark" if ok == "watermark" else "confirm")
                if ok == "watermark":
                    log(f"Shot {n + 1}: rejected a watermarked clip ({streak[n]} in a row): {name} ({wm.get('what') or 'watermark'}, {wm.get('location')}, confidence {wm.get('confidence')}"
                        + ("" if wm.get("action") != "reject" or not wm.get("why") else f"; {wm['why']}") + ")")
                else:
                    log(f"Shot {n + 1}: rejected \"{name}\" - {ok}: {v.get('ok_frames')} of {len(v.get('frames') or [])} cut frames show the subject "
                        f"(frames showed: {'; '.join(f.get('seen') or 'something else' for f in v.get('frames') or [])})"
                        + ("; also a watermark" if wm.get("action") == "reject" else "") + f", {streak[n]} in a row")
                if streak[n] >= cap: log(f"Shot {n + 1}: {cap} clips rejected in a row; no footage for this shot, marked weak"); best = None; break
                continue
            best["rejected"] = "download failed"
        reached = any(c.get("score") is not None and c["id"] not in used and passes(c["score"], threshold) for c in cands)   # before this beat's clip is marked used
        if best: streak[n] = 0; kinds[n] = []; used.add(best["id"]); chosen[n] = best
        records[str(n)] = record(b["target"], b["query"], retry, threshold, cands, best, getattr(embedder, "name", None))
        if streak[n] >= cap: records[str(n)]["weak_reason"] = "watermark cap" if set(kinds[n]) == {"watermark"} else "quality cap"
        elif not best and short.get(n):
            records[str(n)]["weak_reason"] = "time budget"
            log(f"Shot {n + 1} \"{b['target']}\": no usable clip within the time budget ({len(cands)} candidates looked at); no footage for this shot, marked weak")
        elif not best:
            records[str(n)]["weak_reason"] = "no clip passed the check" if reached else "no clip at threshold"
            log(f"No clip at the threshold for shot {n + 1} \"{b['target']}\": best score {records[str(n)]['best_score']} (needs {threshold}); no footage for this shot, marked weak" if not reached
                else f"Shot {n + 1} \"{b['target']}\": no clip at the threshold passed the check; no footage for this shot, marked weak")
        saved[str(n)] = {"target": b["target"], "query": b["query"], "candidates": [pool_entry(c) for c in cands]}
    match.pool = {"model": getattr(embedder, "name", None), "beats": saved}     # everything needed to score this run again without fetching
    return records, chosen


POOL_KEYS = ("id", "source", "title", "author", "license", "url", "fetch", "thumb", "duration", "motion", "rejected", "query", "best_t", "vision", "error")


def pack(vec):
    """An embedding as short text (half-precision floats, base64): about 1.4 kB per clip."""
    import base64, numpy as np
    return base64.b64encode(np.asarray(vec, dtype="float16").tobytes()).decode("ascii")


def unpack(text):
    import base64, numpy as np
    return np.frombuffer(base64.b64decode(text), dtype="float16").astype("float64").tolist()


def pool_entry(c):
    e = {k: c.get(k) for k in POOL_KEYS}
    e["duration"] = None if e["duration"] is None else float(e["duration"]); e["motion"] = None if e["motion"] is None else float(e["motion"])
    e["vec"] = pack(c["vec"]) if c.get("vec") is not None else None
    e["vecs"] = [pack(v) for v in c["vecs"]] if c.get("vecs") else None; e["vec_ts"] = c.get("vec_ts")      # one per scored frame (old pools have only "vec")
    return e


def rescore(pool, embedder, threshold, targets=None, previous=None):
    """Score a saved candidate pool again, with no fetching: only the targets are embedded. targets: {beat: new target}
    to try different wording. Returns records like match(); each has "rescored" and, when the winner differs from
    `previous`, "changed"."""
    if pool.get("model") != getattr(embedder, "name", None):
        raise SystemExit(f"This pool was embedded with {pool.get('model')}; it cannot be rescored with {getattr(embedder, 'name', None)} without fetching the clips again.")
    beats = sorted(pool["beats"], key=int); tg = {b: clean_target((targets or {}).get(b) or (targets or {}).get(int(b)) or pool["beats"][b]["target"]) for b in beats}
    tvecs = embedder.texts([tg[b] for b in beats]); used, out = set(), {}
    for b, tvec in zip(beats, tvecs):
        cands = [dict(c) for c in pool["beats"][b]["candidates"]]
        for c in cands:
            c["score"] = None
            if not c.get("vec") or c.get("rejected"): continue
            vs = [unpack(x) for x in c["vecs"]] if c.get("vecs") else [unpack(c["vec"])]; sims = [cosine(tvec, v) for v in vs]; top = max(range(len(sims)), key=sims.__getitem__)
            c["score"] = sims[top]
            if c.get("vecs"): c["scores"] = [round(x, 4) for x in sims]; c["best_t"] = (c.get("vec_ts") or [c.get("best_t")] * len(vs))[top]
        best = choose(cands, used)
        if best and not passes(best["score"], threshold): best = None          # same gate as match(): a clip under the threshold is not used
        if best: used.add(best["id"])
        rec = record(tg[b], pool["beats"][b]["query"], None, threshold, cands, best, pool.get("model")); rec["rescored"] = True
        old = (previous or {}).get(b) or {}
        rec["changed"] = bool(old) and old.get("chosen") != rec["chosen"]
        if old.get("chosen") == rec["chosen"]:                       # same clip: keep what was recorded about how it was cut
            for c, oc in ((c, oc) for c in rec["candidates"] for oc in old.get("candidates", []) if oc.get("id") == c["id"] and oc.get("reframe")): c["reframe"] = oc["reframe"]
        out[b] = rec
    return out


def score_delivered(scenes, folder, embedder, threshold):
    """Clips that arrived ready-made (the grabber on your PC): score each against its target and mark weak ones."""
    beats = [(i, s["target"]) for i, s in enumerate(scenes) if s.get("target") and os.path.exists(f"{folder}/clips/{i:02d}.mp4")]
    if not beats: return {}
    tv = embedder.texts([t for _, t in beats]); out = {}
    for (i, target), tvec in zip(beats, tv):
        c = {"id": f"delivered:{i:02d}", "source": "grabber", "title": f"{i:02d}.mp4", **probe(f"{folder}/clips/{i:02d}.mp4")}
        c["rejected"] = "unreadable" if c["frame"] is None else None
        if not c["rejected"]: c["score"] = cosine(tvec, embedder.images([c["frame"]])[0])
        out[str(i)] = record(target, target, None, threshold, [c], c if not c["rejected"] else None, embedder.name)
    return out


# ---------------------------------------------------------------- calibration
def distribution(scores):
    return {"n": len(scores), "min": round(min(scores), 4), **{f"p{p}": round(percentile(scores, p), 4) for p in (10, 25, 50, 75, 90)},
            "max": round(max(scores), 4), "mean": round(sum(scores) / len(scores), 4)}


def calibrate(pairs, embedder, frame_of, out=CALIBRATION):
    """pairs: [{"clip", "target", "niche"?}]; frame_of(pair) -> PIL middle frame (None skips the pair). Prints everything so
    the threshold can be audited: the matched and mismatched distributions, the default, per-niche results, false positives."""
    frames = [frame_of(p) for p in pairs]; ok = [k for k, f in enumerate(frames) if f is not None]
    tv = embedder.texts([pairs[k]["target"] for k in ok]); iv = embedder.images([frames[k] for k in ok])
    rows = [{"clip": pairs[k]["clip"], "niche": pairs[k].get("niche") or "unlabelled", "target": pairs[k]["target"],
             "score": round(cosine(t, v), 4)} for k, t, v in zip(ok, tv, iv)]
    wrong = [(a, round(cosine(tv[a], iv[b]), 4)) for a in range(len(ok)) for b in range(len(ok)) if a != b]   # every target against every other clip
    match_d, wrong_d = distribution([r["score"] for r in rows]), distribution([w for _, w in wrong])
    default = round(percentile([r["score"] for r in rows], THRESHOLD_PCT), 4)
    fp = lambda ws: round(sum(1 for w in ws if w >= default) / len(ws), 4) if ws else None
    misses = [r for r in rows if r["score"] < default]
    niches = {}
    for n in sorted({r["niche"] for r in rows}):
        sc = [r["score"] for r in rows if r["niche"] == n]
        niches[n] = {"n": len(sc), "matched": distribution(sc), "p10": round(percentile(sc, THRESHOLD_PCT), 4),
                     "false_positive_rate": fp([w for a, w in wrong if rows[a]["niche"] == n])}
    print(f"CALIBRATION  model={embedder.name}  pairs={len(rows)}")
    for r in sorted(rows, key=lambda r: r["score"]): print(f"  {r['score']:.4f}  {r['niche']:<20} {r['clip']:<28} {r['target']}")
    print("matched pairs:   ", json.dumps(match_d)); print("mismatched pairs:", json.dumps(wrong_d))
    print(f"default threshold = p{THRESHOLD_PCT} of matched pairs = {default}  "
          f"(mismatched pairs at or above it: {sum(1 for _, w in wrong if w >= default)} of {len(wrong)})")
    print(f"false-positive rate at the default (mismatched combinations scoring >= {default}): {fp([w for _, w in wrong])}")
    print(f"miss rate (matched pairs under the default): {len(misses)} of {len(rows)} = {round(len(misses) / len(rows), 4) if rows else None}")
    for r in misses: print(f"  miss  {r['score']:.4f}  {r['niche']:<20} {r['clip']:<28} {r['target']}")
    for n, d in niches.items():
        print(f"niche {n:<22} n={d['n']:<3} p10={d['p10']:.4f}  matched={json.dumps(d['matched'])}  false-positive rate={d['false_positive_rate']}")
    prev = {}
    try:
        if out:
            with open(out) as fh: prev = {k: v for k, v in json.load(fh).items() if k in ("threshold", "threshold_note")}   # set by hand: kept when the file is rewritten
    except (OSError, ValueError): pass
    at = prev.get("threshold", default); misses_at = [r for r in rows if r["score"] < at]
    at_stats = {"threshold": at, "miss_rate": round(len(misses_at) / len(rows), 4) if rows else None, "false_positive_rate": round(sum(1 for _, w in wrong if w >= at) / len(wrong), 4) if wrong else None}
    print(f"working threshold = {at} ({'set by hand' if 'threshold' in prev else 'the default'}): miss rate {at_stats['miss_rate']}, false-positive rate {at_stats['false_positive_rate']}")
    res = {"model": embedder.name, "default": default, **prev, "threshold": at,
           "threshold_note": prev.get("threshold_note") or f"p{THRESHOLD_PCT} of the matched scores: {THRESHOLD_PCT}% of the hand-matched pairs fall under it (the false-weak rate)", "at_threshold": at_stats, "percentile": THRESHOLD_PCT, "matched": match_d, "mismatched": wrong_d,
           "mismatched_above_default": fp([w for _, w in wrong]), "false_positive_rate": fp([w for _, w in wrong]),
           "niches": niches, "misses": [{k: r[k] for k in ("clip", "niche", "target", "score")} for r in misses], "pairs": rows}
    if out: json.dump(res, open(out, "w"), indent=1)
    return res


def calibrate_main():
    """Reads each pair's stored middle frame from calibration/frames: no network. Pairs without a frame file are skipped."""
    from PIL import Image
    pairs = json.load(open(PAIRS))["pairs"]; base = os.path.dirname(PAIRS)

    def frame_of(p):
        path = os.path.join(base, p["frame"]) if p.get("frame") else None
        if not path or not os.path.exists(path): print("skipped (no frame):", p.get("clip"), p.get("frame")); return None
        return Image.open(path).convert("RGB")
    return calibrate(pairs, ClipEmbedder(), frame_of)
