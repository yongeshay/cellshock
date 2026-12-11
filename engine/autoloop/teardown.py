"""Teardown of every ingested video for the autonomous loop.  python -m engine.autoloop.teardown [--limit N] [--redo] [--hash H]

Reads data/autoloop/videos/<hash>.json (written by ingest) and writes data/autoloop/teardowns/<hash>.json, the permanent store keyed by url hash. A finished teardown is never
overwritten unless --redo. A teardown that stopped on an error carries an "error" field and is retried by the next run (it is not "finished").

Per video:
  transcript   subs (.vtt -> plain text + timed segments) when present; else ASR with sherpa-onnx Whisper tiny.en (downloaded once from the k2-fsa sherpa-onnx GitHub releases into
               ~/.cache/cellshock-models); if that fails "" with transcript_source "none". transcript_source: subs | asr | none. Whisper has no word times, so ASR segments are
               the first 2 s (this is the hook text) and then 25 s chunks.
  cuts         {"count", "shots", "pacing_s" (average shot length), "per_min"} from engine.reframe.detect_cuts (ffmpeg scene score).
  hook         {"text": transcript of the first 2 s, "visual", "overlay_text"} - ONE Haiku image call over frames at 0.0, 1.0, 1.9 s (role classify, purpose hook_visual).
  comments     ONE Haiku call (classify, purpose comment_clusters): <= 6 themes {"theme","count","examples"[<=2]}; [] with no model call when there are no comments.
  brief        ONE Sonnet call (write, purpose teardown_brief): structure {"beats","cta"}, niche_fit 0-1, audience, why_viral and reusable_brief (our OWN idea, in the shape
               engine.agents.writers.script_from_brief consumes, 5-7 scenes of {"text","shot":{"query","alts","science"},"target","subject"}, subject contained in target).
  audio_trending  true when the music id/title is in >= 2 videos (this one included) of the same niche in data/autoloop/videos, or among the niche report's top_music
               (data/autoloop/niches/<slug>.json); false otherwise; null with no music info.
  velocity     views per hour since upload (age floored at 1 h; age is measured at fetched_at when known, else now); velocity_ratio = velocity / max(followers, 1000).
  cost         {"est_usd","input_tokens","output_tokens","calls"} of this teardown, from the engine.usage records made during it.
Every model call is wrapped in the budget ledger (budget.Ledger.metered). A model failure (including a bad reply) ends that video with an "error" field and the run goes on;
BudgetExceeded ends the whole run cleanly (nothing is written for the video it hit)."""
import argparse, collections, datetime, json, os, re, subprocess, sys, tarfile, tempfile, time, urllib.request

from engine import usage
from engine.autoloop import budget as B

ROOT = B.ROOT
FOLLOWER_FLOOR = 1000
HOOK_S = 2.0
HOOK_FRAMES = (0.0, 1.0, 1.9)
TRANSCRIPT_WORDS = 600
MAX_COMMENTS = 50
MAX_THEMES = 6
MIN_SCENES, MAX_SCENES = 5, 7
ASR_CHUNK_S = 25.0
ASR_MODEL = "sherpa-onnx-whisper-tiny.en"
ASR_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2"
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.expanduser("~/.cache/cellshock-models"))
# what the ledger is told to expect of the next call (check() refuses a call that could cross the cap)
EST_HAIKU, EST_SONNET = 0.004, 0.03
BRIEF_MAX_TOKENS = 5000


class ModelFailure(Exception):
    """A model call failed or answered with something unusable: this video stops here with an error."""


class SceneShortage(ModelFailure):
    """The reusable_brief had fewer usable scenes than MIN_SCENES (the one case that is retried once)."""


RETRY_NOTE = "\n\nYour reply must be complete JSON; reusable_brief.scenes must hold 5-7 scene objects in the given shape."
RAW_REPLY_CHARS = 3000


def log(*a): print("[teardown]", *a, flush=True)


def slugify(s): return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "niche"


def paths(root=None):
    root = root or ROOT; d = os.path.join(root, "data", "autoloop")
    return {"root": root, "data": d, "videos": os.path.join(d, "videos"), "teardowns": os.path.join(d, "teardowns"), "niches": os.path.join(d, "niches")}


def resolve(p, root):
    return None if not p else (p if os.path.isabs(p) else os.path.join(root, p))


# ---------------------------------------------------------------- transcript
_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_TAG = re.compile(r"<[^>]*>")


def _secs(m):
    h, mi, s, ms = m.groups(); return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_vtt(text):
    """[{"start","end","text"}] from WebVTT. Tags and positioning are dropped; the rolling lines of YouTube auto-captions (a cue repeating the previous cue's last line) are
    kept once. Cues with nothing new are skipped."""
    out, seen_last = [], []
    for block in re.split(r"\n\s*\n", str(text or "").replace("\r", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        i = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if i is None: continue                                  # header, NOTE, STYLE, REGION
        a, _, b = lines[i].partition("-->"); ma, mb = _TS.search(a), _TS.search(b)
        if not ma or not mb: continue
        body = [re.sub(r"\s+", " ", _TAG.sub("", l)).strip() for l in lines[i + 1:]]
        body = [l for l in body if l]
        new = [l for l in body if l not in seen_last]
        seen_last = body or seen_last
        if new: out.append({"start": round(_secs(ma), 3), "end": round(_secs(mb), 3), "text": " ".join(new)})
    return out


def segments_text(segs): return re.sub(r"\s+", " ", " ".join(s["text"] for s in segs)).strip()


def hook_text(segs, upto=HOOK_S):
    """The transcript of the first `upto` seconds: every segment that starts before it."""
    return segments_text([s for s in segs if s["start"] < upto])


def fetch_asr_model():
    """Directory of the Whisper tiny.en model, downloaded once into the models cache. Raises on any failure."""
    d = os.path.join(MODELS_DIR, ASR_MODEL)
    if os.path.exists(os.path.join(d, "tiny.en-tokens.txt")): return d
    os.makedirs(MODELS_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS_DIR) as tmp:
        tar = os.path.join(tmp, "m.tar.bz2"); log("downloading", ASR_URL)
        urllib.request.urlretrieve(ASR_URL, tar)
        with tarfile.open(tar) as t: t.extractall(tmp, filter="data")
        os.replace(os.path.join(tmp, ASR_MODEL), d)
    return d


def _audio(src, start=0.0, dur=None):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", *(["-t", f"{dur:.3f}"] if dur else []), "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, timeout=300)
    return np.frombuffer(r.stdout, dtype=np.float32)


def asr_segments(src, duration):
    """[{"start","end","text"}] with Whisper tiny.en: the first 2 s alone (the hook), then ASR_CHUNK_S chunks. Raises when the model or the audio is unusable."""
    import sherpa_onnx
    d = fetch_asr_model()
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=f"{d}/tiny.en-encoder.int8.onnx", decoder=f"{d}/tiny.en-decoder.int8.onnx", tokens=f"{d}/tiny.en-tokens.txt",
                                                     language="en", task="transcribe", num_threads=2)
    segs, t = [], 0.0
    cuts = [0.0, HOOK_S]
    while cuts[-1] < duration: cuts.append(cuts[-1] + ASR_CHUNK_S)
    for a, b in zip(cuts, cuts[1:]):
        if a >= duration: break
        x = _audio(src, a, min(b, duration) - a)
        if len(x) < 1600: continue
        s = rec.create_stream(); s.accept_waveform(16000, x); rec.decode_stream(s)
        txt = re.sub(r"\s+", " ", s.result.text or "").strip()
        if txt: segs.append({"start": round(a, 3), "end": round(min(b, duration), 3), "text": txt})
    return segs


def transcribe(v, root, duration):
    """-> (text, segments, source)"""
    subs = resolve(v.get("subs"), root)
    if subs and os.path.exists(subs):
        try:
            with open(subs, encoding="utf-8", errors="replace") as fh: segs = parse_vtt(fh.read())
            if segs: return segments_text(segs), segs, "subs"
        except OSError: pass
    media = resolve(v.get("media"), root)
    if media and os.path.exists(media):
        try:
            segs = asr_segments(media, duration or 60.0)
            if segs: return segments_text(segs), segs, "asr"
        except Exception as e:
            log("ASR unavailable:", str(e)[:160])
    return "", [], "none"


# ---------------------------------------------------------------- video: cuts and frames
def video_duration(media):
    from engine import reframe
    try: return float(reframe.video_info(media)[3]) or 0.0
    except Exception: return 0.0


def cut_stats(media, duration=None):
    """{"count", "shots", "pacing_s", "per_min"}; cuts closer than reframe.MIN_SHOT to each other or to the ends are merged away."""
    from engine import reframe
    duration = duration or video_duration(media)
    if not duration: return None
    shots = reframe.shots_from_cuts(reframe.detect_cuts(media), duration)
    n = len(shots) - 1
    return {"count": n, "shots": len(shots), "pacing_s": round(duration / len(shots), 3), "per_min": round(n / duration * 60, 2)}


def hook_frames(media, duration):
    """JPEG bytes at 0.0, 1.0 and 1.9 s (clamped to the clip)."""
    out = []
    for t in HOOK_FRAMES:
        t = max(0.0, min(t, (duration or t) - 0.1)) if duration else t
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", media, "-frames:v", "1", "-vf", "scale=512:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                           capture_output=True, timeout=120)
        if r.stdout: out.append(r.stdout)
    return out


# ---------------------------------------------------------------- numbers
def velocity(v, now=None):
    """(views per hour since upload, ratio to max(followers, 1000)); (None, None) when views or the upload time are unknown."""
    views, ts = v.get("views"), v.get("upload_ts")
    if views is None or not ts: return None, None
    at = v.get("fetched_at"); t = None
    if isinstance(at, (int, float)): t = float(at)
    elif isinstance(at, str):
        try: t = datetime.datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
        except ValueError: t = None
    t = t if t and t > ts else (now if now is not None else time.time())
    vel = float(views) / max((t - float(ts)) / 3600, 1.0)
    return round(vel, 3), round(vel / max(float(v.get("followers") or 0), FOLLOWER_FLOOR), 5)


def _music_keys(m):
    if not isinstance(m, dict): return set()
    k = set()
    if m.get("id"): k.add("id:" + str(m["id"]).strip().lower())
    if m.get("title"): k.add("t:" + re.sub(r"[^a-z0-9]+", " ", str(m["title"]).lower()).strip())
    return k


def audio_trending(v, root=None, videos=None):
    """See the module doc. `videos`: the list of video records to count (default: every data/autoloop/videos/*.json)."""
    keys = _music_keys(v.get("music"))
    if not keys: return None
    P = paths(root)
    if videos is None: videos = load_videos(root)
    n = 0
    for o in videos:
        if o.get("niche") == v.get("niche") and _music_keys(o.get("music")) & keys: n += 1
    if n >= 2: return True
    try:
        with open(os.path.join(P["niches"], slugify(v.get("niche")) + ".json")) as fh: top = json.load(fh).get("top_music") or []
    except (OSError, ValueError, AttributeError): top = []
    for m in top:
        if isinstance(m, dict) and _music_keys({"id": m.get("id"), "title": m.get("title")}) & keys: return True
    return False


def load_videos(root=None):
    out, d = [], paths(root)["videos"]
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            try:
                with open(os.path.join(d, f)) as fh: o = json.load(fh)
            except (OSError, ValueError): continue
            if isinstance(o, dict): out.append(o)
    return out


# ---------------------------------------------------------------- model calls
def _json_of(text):
    m = re.search(r"[\[{].*[\]}]", str(text or ""), re.S)
    if not m: raise ModelFailure(f"no JSON in reply: {str(text)[:120]}")
    try: return json.loads(m.group(0))
    except ValueError as e: raise ModelFailure(f"bad JSON in reply: {e}")


def _guard(ledger, fn, est):
    """Run a model call under the ledger. BudgetExceeded passes through; anything else becomes ModelFailure (the brain raises SystemExit on API errors)."""
    try: return ledger.metered(fn, next_est=est)
    except B.BudgetExceeded: raise
    except ModelFailure: raise
    except (Exception, SystemExit) as e: raise ModelFailure(f"{type(e).__name__}: {str(e)[:200]}")


def hook_visual(brain, ledger, frames):
    prompt = ("These are three frames from the first two seconds of a short video, at 0.0 s, 1.0 s and 1.9 s. Describe what is shown (subject, action, framing) and transcribe any on-screen text. "
              'Reply as JSON: {"visual": "one or two plain sentences", "overlay_text": "all on-screen text, or empty string"}')
    txt = _guard(ledger, lambda: brain.look(prompt, frames, role="classify", purpose="hook_visual", max_tokens=400), EST_HAIKU)
    try: o = _json_of(txt)
    except ModelFailure: o = {"visual": str(txt).strip()[:400], "overlay_text": ""}
    o = o if isinstance(o, dict) else {}
    return {"visual": str(o.get("visual") or "").strip(), "overlay_text": str(o.get("overlay_text") or "").strip()}


def comment_clusters(brain, ledger, comments):
    comments = sorted([c for c in comments or [] if isinstance(c, dict) and str(c.get("text") or "").strip()], key=lambda c: -int(c.get("likes") or 0))[:MAX_COMMENTS]
    if not comments: return []
    system = "You cluster the comments under a short video into themes. Be literal; never invent comments."
    prompt = ("Cluster these comments into at most 6 themes (e.g. praise, question, joke, personal story, disagreement, request). For each theme give the number of comments in it and up to 2 verbatim "
              'example comments. Reply as JSON: {"clusters":[{"theme":"...","count":3,"examples":["..."]}]}\nComments:\n'
              + "\n".join(f"- ({int(c.get('likes') or 0)} likes) {str(c['text'])[:200]}" for c in comments))
    out = _guard(ledger, lambda: brain.ask_json(system, prompt, role="classify", purpose="comment_clusters", max_tokens=900), EST_HAIKU)
    rows = out.get("clusters") if isinstance(out, dict) else out
    res = []
    for r in rows or []:
        if isinstance(r, dict) and str(r.get("theme") or "").strip():
            try: n = int(r.get("count") or 0)
            except (TypeError, ValueError): n = 0
            res.append({"theme": str(r["theme"]).strip(), "count": n, "examples": [str(x)[:200] for x in (r.get("examples") or [])[:2]]})
    return res[:MAX_THEMES]


SCENE_RULES = ("5-7 scenes, one short spoken sentence each (6-14 words). Every scene is one stock-footage shot: \"shot\": {\"query\": \"2-5 word stock-footage search of what the camera literally sees\", "
               "\"alts\": [\"2 other searches\"], \"science\": true|false}, \"target\": at most 12 words saying what the camera sees (concrete nouns and actions, no text on screen), "
               "\"subject\": the ONE concrete noun (1-2 words) the camera must show, and the target MUST contain it. Everything must be filmable from stock footage. "
               "Each scene object's spoken line goes in \"text\" (not \"voice\", \"narration\" or any other key).")


SCENE_TEXT_KEYS = ("text", "line", "narration", "voice", "voiceover", "vo", "spoken", "script")   # first non-empty one is the scene's spoken line


def _scene_of(s):
    """One raw scene -> {"text","shot":{"query","alts","science"},"target","subject"} or None. Text from the first non-empty of SCENE_TEXT_KEYS; the query from shot.query /
    shot.stock_query, from a string shot, or from the scene's own query / stock_query."""
    if not isinstance(s, dict): return None
    text = str(next((s.get(k) for k in SCENE_TEXT_KEYS if str(s.get(k) or "").strip()), "")).strip()
    sh = s.get("shot")
    d = sh if isinstance(sh, dict) else {}
    q = str((d.get("query") or d.get("stock_query")) if d else (sh if isinstance(sh, str) else "") or s.get("query") or s.get("stock_query") or "").strip()
    if not text or not q: return None
    alts = d.get("alts") or s.get("alts") or []
    return {"text": text, "shot": {"query": q, "alts": [str(a) for a in alts][:2] if isinstance(alts, list) else [], "science": bool(d.get("science", s.get("science")))},
            "target": str(s.get("target") or q).strip(), "subject": str(s.get("subject") or q.split()[-1]).strip().lower()}


def valid_brief(b, niche="", url="", extra_scenes=None):
    """Checks a reusable_brief against the generator's shape and returns a cleaned copy; raises ModelFailure when it cannot be used. Scenes are read from
    reusable_brief.scenes, else reusable_brief.shots, else `extra_scenes` (the reply's top-level scenes)."""
    from engine import retrieval
    if not isinstance(b, dict): raise SceneShortage("reusable_brief is not an object")
    raw = next((x for x in (b.get("scenes"), b.get("shots"), extra_scenes) if isinstance(x, list) and x), [])
    scenes = [c for c in (_scene_of(s) for s in raw) if c]
    if not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        if len(scenes) > MAX_SCENES: scenes = scenes[:MAX_SCENES]
        else: raise SceneShortage(f"reusable_brief has {len(scenes)} usable scenes, need {MIN_SCENES}-{MAX_SCENES}")
    retrieval.validate_targets(scenes, [], None, log=lambda *a, **k: None)   # puts a missing subject at the start of its target
    for s in scenes: s["target"] = " ".join(s["target"].split()[:12])
    bad = [i for i, s in enumerate(scenes) if not retrieval.subject_ok(s["target"], s["subject"])]
    for i in bad: scenes[i]["target"] = " ".join((scenes[i]["subject"] + " " + scenes[i]["target"]).split()[:12])
    if any(not retrieval.subject_ok(s["target"], s["subject"]) for s in scenes): raise ModelFailure("a scene target does not contain its subject")
    hook = str(b.get("hook") or "").strip()
    if not hook: raise ModelFailure("reusable_brief has no hook")
    return {"angle": str(b.get("angle") or "").strip(), "hook": hook, "beats": [str(x) for x in (b.get("beats") or [])], "scenes": scenes,
            "niche": niche, "source_urls": [url] if url else [], "why_viral": str(b.get("why_viral") or "").strip()}


def copied_phrases(brief, transcript, n=6):
    """Runs of n words that a scene line shares with the source transcript (a sign the brief copies the video's wording)."""
    w = re.findall(r"[a-z0-9']+", str(transcript).lower()); grams = {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    hits = []
    for s in brief["scenes"]:
        t = re.findall(r"[a-z0-9']+", s["text"].lower())
        hits += [g for g in {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)} if g in grams]
    return hits


def brief_call(brain, ledger, ctx):
    words = ctx["transcript"].split(); tr = " ".join(words[:TRANSCRIPT_WORDS]) + (" ..." if len(words) > TRANSCRIPT_WORDS else "")
    system = ("You are a short-form video strategist. You take a viral video apart and explain why it works, then invent OUR OWN video from that insight. "
              "Never reuse the video's wording or footage; our video is built from stock footage and a calm voice-over.")
    prompt = (f"Niche: {ctx['niche']}\nTitle: {ctx['title']}\nDescription: {ctx['description'][:500]}\nTranscript ({ctx['transcript_source']}): {tr or '(none)'}\n"
              f"Cuts: {json.dumps(ctx['cuts'])}\nHook: {json.dumps(ctx['hook'])}\nMusic: {json.dumps(ctx['music'])}\nComment themes: {json.dumps(ctx['comment_clusters'])}\n"
              f"Views {ctx['views']}, followers {ctx['followers']}, views/hour {ctx['velocity']}, velocity vs creator size {ctx['velocity_ratio']}\n\n"
              "Return JSON: {\"niche_fit\": 0-1 (how well this video fits the niche), \"audience\": \"who watches and why\", \"structure\": {\"beats\": [\"short beat\", ...], \"cta\": \"the call to action, or none\"}, "
              "\"why_viral\": \"2-4 sentences\", \"reusable_brief\": {\"angle\": \"our own angle\", \"hook\": \"our own opening line\", \"beats\": [\"...\"], \"scenes\": [scene, ...], \"why_viral\": \"the mechanism we reuse\"}}\n"
              "Scenes: " + SCENE_RULES)
    out = brief = None
    for attempt in (1, 2):
        p = prompt if attempt == 1 else prompt + RETRY_NOTE
        out = _guard(ledger, lambda: brain.ask_json(system, p, role="write", purpose="teardown_brief", max_tokens=BRIEF_MAX_TOKENS), EST_SONNET)
        if not isinstance(out, dict): raise ModelFailure("brief reply is not an object")
        try: brief = valid_brief(out.get("reusable_brief"), ctx["niche"], ctx["url"], out.get("scenes")); break
        except SceneShortage as e:
            if attempt == 2:
                e.raw = (out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str))[:RAW_REPLY_CHARS]; raise
            log(ctx.get("url"), "brief had too few scenes; retrying once")
    st = out.get("structure") if isinstance(out.get("structure"), dict) else {}
    try: fit = max(0.0, min(1.0, float(out.get("niche_fit"))))
    except (TypeError, ValueError): fit = None
    brief["why_viral"] = brief["why_viral"] or str(out.get("why_viral") or "")
    return {"niche_fit": fit, "audience": str(out.get("audience") or "").strip(), "structure": {"beats": [str(x) for x in (st.get("beats") or [])], "cta": str(st.get("cta") or "").strip()},
            "why_viral": str(out.get("why_viral") or "").strip(), "reusable_brief": brief}


# ---------------------------------------------------------------- one video
def cost_of(calls):
    s = usage.summarize(calls)
    return {"est_usd": s["est_usd"], "input_tokens": s["input_tokens"], "output_tokens": s["output_tokens"], "calls": s["calls"]}


def teardown_one(v, brain, ledger, root=None, now=None, videos=None):
    """Returns the teardown dict (with "error" when a model call failed). Raises BudgetExceeded."""
    P = paths(root); root = P["root"]; t0 = len(usage.peek())
    t = {"hash": v.get("hash"), "url": v.get("url"), "platform": v.get("platform"), "niche": v.get("niche"), "created_at": usage.now()}
    media = resolve(v.get("media"), root); media = media if media and os.path.exists(media) else None
    duration = (video_duration(media) if media else 0) or float(v.get("duration") or 0)
    t["transcript"], segs, t["transcript_source"] = transcribe(v, root, duration); t["transcript_segments"] = segs
    t["cuts"] = None
    if media:
        try: t["cuts"] = cut_stats(media, duration)
        except Exception as e: log(v.get("hash"), "cut detection failed:", str(e)[:120])
    t["velocity"], t["velocity_ratio"] = velocity(v, now)
    t["audio_trending"] = audio_trending(v, root, videos)
    t["music"] = v.get("music")
    t["hook"] = {"text": hook_text(segs), "visual": None, "overlay_text": None}
    try:
        frames = hook_frames(media, duration) if media else []
        if frames: t["hook"].update(hook_visual(brain, ledger, frames))
        t["comment_clusters"] = comment_clusters(brain, ledger, v.get("comments"))
        ctx = {"niche": v.get("niche") or "", "title": str(v.get("title") or ""), "description": str(v.get("description") or ""), "transcript": t["transcript"],
               "transcript_source": t["transcript_source"], "cuts": t["cuts"], "hook": t["hook"], "music": v.get("music"), "comment_clusters": t["comment_clusters"],
               "views": v.get("views"), "followers": v.get("followers"), "velocity": t["velocity"], "velocity_ratio": t["velocity_ratio"], "url": v.get("url") or ""}
        t.update(brief_call(brain, ledger, ctx))
        copied = copied_phrases(t["reusable_brief"], t["transcript"])
        if copied: t["copy_warning"] = copied[:5]
    except ModelFailure as e:
        t["error"] = str(e)
        if getattr(e, "raw", None): t["raw_reply"] = e.raw
    except B.BudgetExceeded:
        t["cost"] = cost_of(usage.peek()[t0:]); raise
    t["cost"] = cost_of(usage.peek()[t0:]) if len(usage.peek()) >= t0 else cost_of([])
    return t


def write_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as fh: json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def finished(path):
    try:
        with open(path) as fh: d = json.load(fh)
    except (OSError, ValueError): return False
    return isinstance(d, dict) and not d.get("error")


def run(root=None, limit=None, redo=False, only=None, brain=None, ledger=None, now=None):
    """Tears down every video without a finished teardown. Returns {"done", "errors", "skipped", "budget_stop"}."""
    P = paths(root); ledger = ledger or (B.Ledger(os.path.join(P["data"], "ledger.json")) if root else B.default())
    videos = load_videos(root); res = {"done": 0, "errors": 0, "skipped": 0, "budget_stop": False}
    todo = []
    for v in videos:
        h = v.get("hash")
        if not h or (only and h != only): continue
        if finished(os.path.join(P["teardowns"], h + ".json")) and not redo: res["skipped"] += 1; continue
        todo.append(v)
    if limit is not None: todo = todo[:max(0, limit)]
    if todo and brain is None:
        if not os.environ.get("ANTHROPIC_API_KEY"): log("ANTHROPIC_API_KEY is not set: nothing to do"); return res
        from engine.providers import get
        brain = get("brain", {"provider": "claude"}, None)
    for v in todo:
        h = v["hash"]; dest = os.path.join(P["teardowns"], h + ".json")
        if os.path.exists(dest) and not redo and finished(dest): continue            # another process got there first
        try: t = teardown_one(v, brain, ledger, root, now, videos)
        except B.BudgetExceeded as e:
            log("budget reached, stopping the teardown run:", e); res["budget_stop"] = True; break
        if t.get("error"): res["errors"] += 1; log(h, "error:", t["error"])
        else: res["done"] += 1; log(h, "done", f"${t['cost']['est_usd']:.4f}")
        write_atomic(dest, t)
    log(f"done {res['done']}, errors {res['errors']}, skipped {res['skipped']}" + (", stopped on budget" if res["budget_stop"] else ""))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tear down ingested videos into data/autoloop/teardowns/<hash>.json")
    ap.add_argument("--limit", type=int, help="at most N videos this run")
    ap.add_argument("--redo", action="store_true", help="overwrite finished teardowns")
    ap.add_argument("--hash", help="only this url hash")
    a = ap.parse_args(argv)
    r = run(limit=a.limit, redo=a.redo, only=a.hash)
    return 0 if not r["budget_stop"] else 2


if __name__ == "__main__":
    sys.exit(main())
