"""Watermark check for footage. A vision model looks at 3 frames of a clip and answers {present, confidence, boxes}.

Rule: a mark seen with confidence above 0.7 rejects the clip. The one exception: the mark is in all 3 frames, in the same
place in each (static), and wholly inside the outer 15% of the frame; then that band is cut off and the clip is kept.
The check runs on the CUT 9:16 clip only, in the same single image call as the subject check (engine/confirm.check_clip); the band is then removed
from the cut clip by a zoom-crop (zoom_crop: one ffmpeg re-encode, still the clip's own 9:16 size). QA reads the stored per-clip results (chosen_results).
The standalone prompt/detect/inspect below remain for the `watermarks` stage; the model is reached through engine/vision.py."""
import io, json, os, re, subprocess

CONFIDENCE, MARGIN, FRAMES, STATIC, CAP = 0.7, 0.15, 3, 0.04, 3   # STATIC: how far a box edge may differ between frames; CAP: rejections in a row per beat
PROMPT = ("These are {n} frames from one stock video clip, in order. Is there a watermark burned into the picture: a logo, a channel or app mark "
          "(for example TikTok, a TV station, a stock-footage library), a username or other overlaid text that is not part of the filmed scene? "
          "Signs, labels and writing that exist in the real scene are NOT watermarks. "
          "Reply with JSON only: {{\"present\": true or false, \"confidence\": 0 to 1 (how sure you are that a watermark is present), "
          "\"boxes\": [one entry per frame, in order: [x0, y0, x1, y1] around every watermark in that frame, or null when that frame has none], "
          "\"what\": \"a few words\"}}. "
          "Box numbers are fractions of the frame width and height with (0, 0) at the top left.")


def jpeg(im, width=512):
    im = im.convert("RGB")
    if im.width > width: im = im.resize((width, max(2, round(im.height * width / im.width))))
    b = io.BytesIO(); im.save(b, "JPEG", quality=88); return b.getvalue()


def _box(b):
    try:
        b = [max(0.0, min(1.0, float(v))) for v in b]
        return b if len(b) == 4 and b[2] > b[0] and b[3] > b[1] else None
    except (TypeError, ValueError): return None


def parse(reply, n=FRAMES):
    """The model's answer as {present, confidence, boxes, box, static, location, what}. box is the union of the per-frame boxes;
    static is True only when every one of the n frames has a box and the boxes agree. A reply that cannot be read raises ValueError."""
    d = reply if isinstance(reply, dict) else json.loads(re.search(r"\{.*\}", str(reply), re.S).group(0))
    conf = max(0.0, min(1.0, float(d.get("confidence") or 0))); present = bool(d.get("present"))
    raw = d.get("boxes") if isinstance(d.get("boxes"), list) else ([d["box"]] if d.get("box") else [])
    boxes = [_box(b) for b in raw][:n]; found = [b for b in boxes if b]
    if not present: conf, boxes, found = 0.0, [], []             # confidence always means "a watermark is present"
    box = [min(b[0] for b in found), min(b[1] for b in found), max(b[2] for b in found), max(b[3] for b in found)] if found else None
    static = len(boxes) == n == len(found) and n >= FRAMES and all(abs(b[k] - found[0][k]) <= STATIC for b in found for k in range(4))
    return {"present": present, "confidence": round(conf, 3), "boxes": boxes, "box": box, "static": static, "location": place(box), "what": str(d.get("what") or "")[:60]}


def place(box):
    """A plain name for where the box is: top-left ... bottom-right."""
    if not box: return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return ("top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle") + "-" + ("left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre")


def window_area(w, h, aspect=9 / 16):
    """Area of the largest 9:16 window that fits in w x h (what the vertical crop can keep)."""
    return min(w, h * aspect) ** 2 / aspect


def decide(res, size=(16, 9)):
    """ok, crop or reject. Reject is the default for any mark above the confidence line. Crop only when the mark is static across
    all 3 frames and wholly inside the outer 15%: crop is [x0, y0, x1, y1] (fractions) of the picture to keep, with the whole band
    on that side removed. When the mark fits in more than one band, the side that costs the vertical window least is cut."""
    if not res or not res.get("present") or res.get("confidence", 0) <= CONFIDENCE: return {"action": "ok", "crop": None}
    box = res.get("box")
    if not box: return {"action": "reject", "crop": None, "why": "no place given"}
    if not res.get("static"): return {"action": "reject", "crop": None, "why": "not in the same place in all 3 frames"}
    W, H = size; keep = {"left": [MARGIN, 0, 1, 1], "right": [0, 0, 1 - MARGIN, 1], "top": [0, MARGIN, 1, 1], "bottom": [0, 0, 1, 1 - MARGIN]}
    fits = [s for s, ok in (("left", box[2] <= MARGIN), ("right", box[0] >= 1 - MARGIN), ("top", box[3] <= MARGIN), ("bottom", box[1] >= 1 - MARGIN)) if ok]
    if not fits: return {"action": "reject", "crop": None, "why": "not inside the outer 15%"}
    side = max(fits, key=lambda s: window_area(W * (keep[s][2] - keep[s][0]), H * (keep[s][3] - keep[s][1])))
    return {"action": "crop", "crop": keep[side], "side": side}


def zoom_keep(side, f=MARGIN):
    """Keep-box (fractions) of a 9:16 clip that removes the outer band of `f` on `side` and the same amount from the other axis, centred;
    the result has the same aspect ratio and is scaled back up."""
    return {"left": [f, f / 2, 1, 1 - f / 2], "right": [0, f / 2, 1 - f, 1 - f / 2], "top": [f / 2, f, 1 - f / 2, 1], "bottom": [f / 2, 0, 1 - f / 2, 1 - f]}[side]


def decide_clip(res):
    """Decision for a CUT 9:16 clip: same rule as decide(), but a crop is a zoom: {"action": "crop", "crop": keep-box, "side"}."""
    d = decide(res, (9, 16))
    if d["action"] == "crop": d = {**d, "crop": [round(v, 4) for v in zoom_keep(d["side"])]}
    return d


def zoom_crop(path, keep, timeout=300):
    """Re-encode the clip at `path` in place: crop to the keep-box and scale back to the clip's own size (so 1080x1920 stays 1080x1920). True on success."""
    try:
        w, h = [int(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                                               capture_output=True, text=True).stdout.strip().split(",")[:2]]
    except ValueError: return False
    tmp = path + ".zoom.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-an", "-vf", f"{crop_filter(keep, w, h)},scale={w}:{h}:flags=lanczos,setsar=1",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", tmp], capture_output=True, text=True, timeout=timeout)
    if r.returncode or not os.path.exists(tmp) or os.path.getsize(tmp) < 1000:
        print("watermark zoom-crop failed:", (r.stderr or "")[-200:])
        try: os.remove(tmp)
        except OSError: pass
        return False
    os.replace(tmp, path); return True


def crop_filter(crop, w, h):
    """ffmpeg crop filter (even numbers) for a keep-box on a w x h picture."""
    x0, y0 = int(crop[0] * w) // 2 * 2, int(crop[1] * h) // 2 * 2
    cw, ch = int((crop[2] - crop[0]) * w) // 2 * 2, int((crop[3] - crop[1]) * h) // 2 * 2
    return f"crop={cw}:{ch}:{x0}:{y0}"


def detect(look, frames):
    """look(prompt, [jpeg bytes]) -> the model's reply. Returns the parsed answer, or {"error": ...} when the model could not be asked."""
    frames = [f for f in frames if f is not None][:FRAMES]
    if not frames: return {"error": "no frames"}
    try: return parse(look(PROMPT.format(n=len(frames)), [jpeg(f) for f in frames]), len(frames))
    except (Exception, SystemExit) as e: return {"error": str(e)[:160]}


def inspect(look, frames):
    """Detection plus the decision, as stored on a candidate."""
    res = detect(look, frames)
    if "error" in res: return {**res, "action": "ok", "crop": None}     # not checked here; the clip is looked at again after the cut
    return {**res, **decide(res, frames[0].size)}


def vision(brain):
    """The brain's image reader, or None when this brain cannot see."""
    return getattr(brain, "look", None)


def sample(path, n=FRAMES, start=0.0, span=None):
    """n frames of a video file at 10%, 50%, 90% of a span. Default: the whole file. span=L: the part the reel shows of a clip for a scene L seconds long, which is
    [start, start + L] of the cut from its first frame (engine/reel/render.py plays the cut with -stream_loop -1), so a time past the end of the file wraps round to its start."""
    from PIL import Image
    try: dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip())
    except ValueError: return []
    length = dur if span is None else max(0.0, float(span))
    out = []
    for k in range(n):
        t = start + length * (0.1 + 0.8 * k / max(1, n - 1))
        if dur > 0 and span is not None: t = t % dur
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf", "scale=512:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                             capture_output=True).stdout
        if raw: out.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return out


def chosen_results(retrieval):
    """{beat: result} for the clips that were chosen, from the stored c["vision"] (no model call). A result is the watermark verdict
    ({present, confidence, what, location, action, ...}), or {"error": ...} when the vision call failed or no model could look."""
    out = {}
    for b in sorted(retrieval or {}, key=int):
        r = retrieval[b]; win = next((c for c in r.get("candidates", []) if c["id"] == r.get("chosen")), None)
        if not win: continue
        v = win.get("vision")
        if not v: out[b] = {"error": "not looked at by a vision model"}
        elif "error" in v: out[b] = {"error": v["error"]}
        elif v.get("unchecked"): out[b] = {"error": v["unchecked"]}
        else: out[b] = {**(v.get("watermark") or {}), **({"cropped": True} if v.get("action") == "crop" else {})}
    return out


def qa_check(scan_out):
    """QA line. A mark in a finished clip is a hard fail (a verdict of reject; results without a verdict: confidence above 0.7); a mark that was
    zoom-cropped out is fine; a check that could not run needs a look."""
    if not scan_out: return None
    order = sorted(scan_out, key=int)
    marked = [b for b in order if scan_out[b].get("action") == "reject" or (scan_out[b].get("action") is None and scan_out[b].get("present") and scan_out[b].get("confidence", 0) > CONFIDENCE)]
    errors = [b for b in order if "error" in scan_out[b]]
    if marked:
        parts = [f"beat {int(b) + 1} ({scan_out[b].get('what') or 'watermark'}, {scan_out[b].get('location') or 'place unknown'}, confidence {scan_out[b]['confidence']})" for b in marked]
        return {"name": "Watermarks", "level": "fail", "pass": False, "marked": [int(b) for b in marked], "detail": "Watermark in the video: " + "; ".join(parts)}
    if errors:
        return {"name": "Watermarks", "level": "warning", "pass": False, "unchecked": [int(b) for b in errors],
                "detail": f"Could not check {len(errors)} of {len(order)} clips: {scan_out[errors[0]]['error']}"}
    cropped = [b for b in order if scan_out[b].get("cropped")]
    return {"name": "Watermarks", "pass": True, "detail": f"No watermark found in the {len(order)} clips" + (f" ({len(cropped)} edge mark(s) cropped out)" if cropped else "")}
