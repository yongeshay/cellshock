"""Reframe a clip to 9:16 without cutting the subject out.

Cuts are found first; each shot is reframed on its own and the shots are joined again. Inside a shot, frames are
sampled every 0.5 s and the subject is looked for in this order: people (MediaPipe Pose, then YOLOv8n), animals and
objects (YOLOv8n), then the most eye-catching region (saliency). For people the region comes from the pose keypoints,
in priority order: head, then torso (up to 6% of the shoulder width may be cropped), then hands (both if they fit,
otherwise one). YOLO only says that a person is there. The window is worked out for every sampled frame and follows
the subject along a smoothed path, so a subject that moves never leaves it:

  crop  the largest 9:16 window, following the subject, with 10% headroom above it and 25% below for captions
  fit   the subject is wider than any 9:16 window (or a person has no keypoints, or one object fills the frame):
        its full width, sharp, over a blurred still of the shot
  pan   the subject is taller than the window: fit to width and pan from the nearest edge toward its centre of mass
  blur  last resort, nothing found at all: centre crop over the blurred still

The crop window is resampled once, straight to 1080x1920 (480 wide if the window itself is under 480 px wide), at the
source frame rate, and never has black bars."""
import os, re, subprocess, tempfile

AR = 9 / 16
OUT_W, SMALL_W = 1080, 480       # output width: 1080; a window under 480 px wide is rendered 480 wide instead
SHOULDER_CROP = 0.06             # share of the shoulder width that may fall outside the window (heads never do)
SMOOTH = 5                       # the window path is a moving average over this many samples
DEAD_ZONE = 0.015                # the tracked window holds still until the smoothed aim drifts this share of the window width
EDGE = 0.01                      # the subject is kept this share of the window away from its edge when there is room
SURE_POSE, SURE_OBJECT = 0.9, 0.7   # one detection this confident is a subject even if it is seen in a single frame
BIG_OBJECT = 0.6                 # an object covering more of the frame than this is the subject, shown with fit
HEAD, FOOT = 0.10, 0.25          # share of the window kept clear above the subject, and below it for captions
STEP = 0.5                       # seconds between sampled frames
FIT_MARGIN = 0.06                # air left either side of a subject shown at full width
NOBODY_AR = 4 / 5                # centre crop used when nothing is found (shown over the blurred still)
SHARP_SCALE, FEATHER = 0.96, 24  # the sharp layer is slightly smaller than the canvas and fades out over 24 px
CUT_THRESHOLD, MIN_SHOT = 0.35, 0.4


# ---------------------------------------------------------------- window maths (pure)
def union(boxes):
    """One region covering every box. Boxes are (x0, y0, x1, y1) in pixels."""
    boxes = [b for b in boxes if b]
    if not boxes: return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def centre_of_mass(boxes):
    """Area-weighted centre of all boxes: where most of the subject is, most of the time."""
    boxes = [b for b in boxes if b]; area = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]; total = sum(area)
    if not total: return None
    return (sum((b[0] + b[2]) / 2 * a for b, a in zip(boxes, area)) / total, sum((b[1] + b[3]) / 2 * a for b, a in zip(boxes, area)) / total)


def clip_box(b, W, H):
    """Keep the part of a box that is inside the frame; None if nothing is."""
    if not b: return None
    x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
    return (x0, y0, x1, y1) if x1 - x0 > 1 and y1 - y0 > 1 else None


def window_size(W, H):
    """The largest 9:16 window that fits in a W x H frame."""
    return (H * AR, float(H)) if W / H >= AR else (float(W), W / AR)


def clamp(v, lo, hi): return max(lo, min(hi, v))


def native(o):
    """The same data with every numpy scalar turned into a plain Python bool, int or float (so it can be saved as JSON)."""
    if isinstance(o, dict): return {str(k): native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [native(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)): return o.item()
    return o


def even(v): return max(2, int(round(v / 2)) * 2)


def out_size(W, H):
    """Output size: 1080x1920, or 480 wide when the crop window itself is under 480 px wide."""
    ww, _ = window_size(W, H)
    w = OUT_W if ww >= SMALL_W else SMALL_W
    return w, even(w / AR)


def place_y(top, bottom, wh, H):
    """Window top so the subject sits in the band between the headroom and the caption area; kept inside the frame."""
    centre = (top + bottom) / 2
    return clamp(centre - (HEAD + (1 - FOOT)) / 2 * wh, 0, max(0, H - wh))


def plan(W, H, subject=None, com=None, centre=None, force_fit=False, keep=None):
    """How to reframe a W x H shot. subject: the region that must stay in view (x0, y0, x1, y1) or None; com: its centre
    of mass; centre: where to aim the window (the subject in its clearest frames); force_fit: show it whole over the blur;
    keep: heads and hands, which a pan must pass over.
    Returns {"mode", "crop": (x, y, w, h)} plus "y_end" for a pan. All numbers are source pixels."""
    subject = clip_box(subject, W, H)
    ww, wh = window_size(W, H)
    if subject is None:
        cw = min(W, H * NOBODY_AR); ch = min(H, cw / AR)
        return {"mode": "blur", "crop": ((W - cw) / 2, (H - ch) / 2, cw, ch)}
    x0, y0, x1, y1 = subject; sw, sh = x1 - x0, y1 - y0; cx = (x0 + x1) / 2
    if sw > ww or force_fit:                      # wider than any 9:16 window (or asked for): keep the whole width, blur behind
        cw = min(W, max(ww if force_fit else 0, sw * (1 + 2 * FIT_MARGIN))); ch = min(H, cw / AR)
        return {"mode": "fit", "crop": (clamp(cx - cw / 2, 0, W - cw), place_y(y0, y1, ch, H), cw, ch)}
    aim = centre[0] if centre else cx             # lean toward the clearest frames, but never push the subject out
    x = clamp(clamp(aim - ww / 2, x1 - ww, x0), 0, W - ww)
    if sh > wh:                                   # taller than the window: start at the subject's edge nearest its centre of mass, move toward it
        cy = clamp(com[1], y0, y1) if com else (y0 + y1) / 2
        from_top = (cy - y0) <= (y1 - cy)
        start = clamp(y0 - HEAD * wh, 0, H - wh) if from_top else clamp(y1 - (1 - FOOT) * wh, 0, H - wh)
        end = clamp(cy - (HEAD + (1 - FOOT)) / 2 * wh, 0, H - wh)
        if (end < start) == from_top: end = start                     # never travel away from the centre of mass
        keep = clip_box(keep, W, H)
        if keep:                                                      # the pan must pass over heads and hands
            lo, hi = clamp(keep[1] - 0.05 * wh, 0, H - wh), clamp(keep[3] - wh, 0, H - wh)
            if from_top: start, end = min(start, lo), max(end, hi)
            else: start, end = max(start, hi), min(end, lo)
        return {"mode": "pan", "crop": (x, start, ww, wh), "y_end": end}
    return {"mode": "crop", "crop": (x, place_y(y0, y1, wh, H), ww, wh)}


def plan_sideways(W, H, subject, com=None, keep=None):
    """A sideways pan over a subject wider than the window: the mirror image of the vertical pan in plan(). The window is
    the normal largest 9:16 window, placed vertically as for a crop; x starts at the subject's edge nearest its centre of
    mass, moves toward it, and is stretched so the sweep passes over `keep` (heads and torsos).
    Returns {"mode": "pan", "crop": (x, y, w, h), "x_end"} or None if there is no subject."""
    subject = clip_box(subject, W, H)
    if subject is None: return None
    ww, wh = window_size(W, H); x0, y0, x1, y1 = subject
    cx = clamp(com[0], x0, x1) if com else (x0 + x1) / 2
    from_left = (cx - x0) <= (x1 - cx)
    start = clamp(x0 - EDGE * ww, 0, W - ww) if from_left else clamp(x1 + EDGE * ww - ww, 0, W - ww)
    end = clamp(cx - ww / 2, 0, W - ww)
    if (end < start) == from_left: end = start                        # never travel away from the centre of mass
    keep = clip_box(keep, W, H)
    if keep:                                                          # the sweep must pass over every head and torso
        lo, hi = clamp(keep[0] - 0.05 * ww, 0, W - ww), clamp(keep[2] - ww, 0, W - ww)
        if from_left: start, end = min(start, lo), max(end, hi)
        else: start, end = max(start, hi), min(end, lo)
    return {"mode": "pan", "crop": (start, place_y(y0, y1, wh, H), ww, wh), "x_end": end}


def visible(p):
    """The part of the source frame that ends up sharp on screen: (x0, y0, x1, y1). For a pan, everything it passes over."""
    x, y, w, h = p["crop"]; ye = p.get("y_end", y); xp = p.get("x_path")
    if "x_end" in p: return (min(x, p["x_end"]), y, max(x, p["x_end"]) + w, y + h)
    if xp: return (min(q[1] for q in xp), min(y, ye), max(q[1] for q in xp) + w, max(y, ye) + h)
    return (x, min(y, ye), x + w, max(y, ye) + h)


def contains(outer, inner, tol=1.0):
    return inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol


def sharp_size(p, ow, oh):
    """Size of the sharp layer in a fit/blur composite: the crop scaled to fit 96% of the canvas."""
    _, _, cw, ch = p["crop"]; s = min(SHARP_SCALE * ow / cw, SHARP_SCALE * oh / ch)
    return even(cw * s), even(ch * s)


def shots_from_cuts(cuts, duration, min_shot=MIN_SHOT):
    """[(start, end)] from cut times; a shot shorter than min_shot is joined to its neighbour."""
    edges = [0.0]
    for c in sorted(cuts):
        if c - edges[-1] >= min_shot and duration - c >= min_shot: edges.append(c)
    edges.append(duration)
    return [(a, b) for a, b in zip(edges, edges[1:])]


def path_expr(points):
    """ffmpeg expression: straight lines through (t, value) points, held before the first and after the last."""
    if len(points) == 1: return f"{points[0][1]:.2f}"
    e = f"{points[-1][1]:.2f}"; tc = f"clip(t,{points[0][0]:.3f},{points[-1][0]:.3f})"
    for (t0, v0), (t1, v1) in reversed(list(zip(points, points[1:]))):
        seg = f"{v0:.2f}+({(v1 - v0) / max(1e-6, t1 - t0):.4f})*({tc}-{t0:.3f})"
        e = f"if(lt({tc},{t1:.3f}),{seg},{e})"
    return e


def path_at(path, t):
    """Window position (x, y) at time t on a path of (t, x, y) points: the same line-through-points rule ffmpeg is given."""
    if t <= path[0][0]: return path[0][1], path[0][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:]):
        if t < t1:
            k = (t - t0) / max(1e-6, t1 - t0); return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
    return path[-1][1], path[-1][2]


def track(needs, W, H, ww, wh, smooth=SMOOTH):
    """Window position for every sample. needs: the region to hold in view per sample (or None where nothing was found).
    Aim at each region, fill the gaps, smooth with a moving average, then pull the window back wherever smoothing would
    let the region slip out. Returns [(x, y)], always inside the frame."""
    n = len(needs); known = [i for i, b in enumerate(needs) if b]
    if not known: return [((W - ww) / 2, (H - wh) / 2)] * n
    aim = {i: (clamp((needs[i][0] + needs[i][2]) / 2 - ww / 2, 0, W - ww), place_y(needs[i][1], needs[i][3], wh, H)) for i in known}
    raw = []
    for i in range(n):
        if i in aim: raw.append(aim[i]); continue
        before = [j for j in known if j < i]; after = [j for j in known if j > i]
        if before and after:
            a, b = before[-1], after[0]; k = (i - a) / (b - a); raw.append((aim[a][0] + (aim[b][0] - aim[a][0]) * k, aim[a][1] + (aim[b][1] - aim[a][1]) * k))
        else: raw.append(aim[before[-1] if before else after[0]])
    half = smooth // 2; out = []; dead = DEAD_ZONE * ww; held = None
    for i in range(n):
        win = raw[max(0, i - half):i + half + 1]
        x, y = sum(p[0] for p in win) / len(win), sum(p[1] for p in win) / len(win)
        if held is not None:                         # dead zone: hold the last position until the aim has drifted far enough, then follow
            if abs(x - held[0]) <= dead: x = held[0]
            if abs(y - held[1]) <= dead: y = held[1]
        b = needs[i]
        if b:                                        # never let the subject out: the window must cover it
            mx = min(EDGE * ww, max(0, (ww - (b[2] - b[0])) / 2)); my = min(EDGE * wh, max(0, (wh - (b[3] - b[1])) / 2))
            if b[2] - b[0] <= ww: x = clamp(x, b[2] + mx - ww, b[0] - mx)
            if b[3] - b[1] <= wh: y = clamp(y, b[3] + my - wh, b[1] - my)
        held = (clamp(x, 0, W - ww), clamp(y, 0, H - wh)); out.append(held)
    return out


def pan_x_path(per, times, W, ww, wh, duration=None):
    """Horizontal window path for a pan: the same machinery as the tracked crop (aim, moving average, dead zone, never let
    the core out, stay in frame), horizontal only. per: [{"need", "core"}] per sample. Returns [(t, x)], or None when
    the window does not move more than a pixel (a plain fixed x then does the job)."""
    boxes = []
    for f in per:
        b = (f["need"] if f["need"] and f["need"][2] - f["need"][0] <= ww + 1 else f["core"]) if f["core"] else None
        boxes.append((b[0], 0, b[2], 1) if b else None)
    if not any(boxes): return None
    xs = [x for x, _ in track(boxes, W, wh, ww, wh)]            # H = wh: no vertical room, so only x is worked out
    if max(xs) - min(xs) <= 1: return None
    path = extend([(round(t, 3), round(x, 2), 0.0) for t, x in zip(times, xs)], duration, W - ww, 0)
    return [(t, x) for t, x, _ in path]


def filtergraph(p, duration, ow, oh):
    """ffmpeg filter for a plan. Crop and pan read one input; fit and blur read three: the blurred still, the shot,
    and the feathered mask. No fps filter anywhere: the source frame rate is kept."""
    x, y, w, h = p["crop"]; w, h = even(w), even(h); x, y = int(x), int(y)
    if p["mode"] == "crop":
        path = p.get("path") or []
        if len(path) > 1 and (max(q[1] for q in path) - min(q[1] for q in path) > 1 or max(q[2] for q in path) - min(q[2] for q in path) > 1):
            return f"crop={w}:{h}:'{path_expr([(q[0], q[1]) for q in path])}':'{path_expr([(q[0], q[2]) for q in path])}',scale={ow}:{oh},setsar=1"
        return f"crop={w}:{h}:{x}:{y},scale={ow}:{oh},setsar=1"
    if p["mode"] == "pan":
        d = max(0.1, duration)
        if "x_end" in p:                                              # sideways pan: x moves linearly in t, y is fixed
            return f"crop={w}:{h}:'{p['crop'][0]:.2f}+({p['x_end'] - p['crop'][0]:.2f})*min(t/{d:.2f},1)':{y},scale={ow}:{oh},setsar=1"
        dy = p["y_end"] - p["crop"][1]; xp = p.get("x_path") or []
        xt = f"'{path_expr(xp)}'" if len(xp) > 1 and max(q[1] for q in xp) - min(q[1] for q in xp) > 1 else x
        return f"crop={w}:{h}:{xt}:'{y}+({dy:.2f})*min(t/{d:.2f},1)',scale={ow}:{oh},setsar=1"
    fw, fh = sharp_size(p, ow, oh)
    return (f"[1:v]crop={w}:{h}:{x}:{y},scale={fw}:{fh},format=yuva420p[fg];[2:v]format=gray[m];[fg][m]alphamerge[fa];"
            f"[0:v][fa]overlay=(W-w)/2:(H-h)/2:shortest=1,format=yuv420p,setsar=1")


# ---------------------------------------------------------------- still images for the composite
def blurred_fill(frame, ow, oh):
    """One held frame, scaled to cover the canvas and blurred hard: a static backdrop that reads as depth of field."""
    from PIL import Image, ImageFilter, ImageEnhance
    sw, sh = ow // 4, oh // 4; fw, fh = frame.size; k = max(sw / fw, sh / fh)
    im = frame.convert("RGB").resize((max(sw, round(fw * k)), max(sh, round(fh * k))), Image.BILINEAR)
    l, t = (im.size[0] - sw) // 2, (im.size[1] - sh) // 2
    im = im.crop((l, t, l + sw, t + sh)).filter(ImageFilter.GaussianBlur(14))          # 14 px at quarter size = 56 px on the canvas
    return ImageEnhance.Brightness(im.resize((ow, oh), Image.BICUBIC)).enhance(0.86)


def feather_mask(w, h, feather=FEATHER):
    """White card that fades to black over `feather` px at every edge."""
    from PIL import Image
    import numpy as np
    xs = np.minimum(np.arange(w), np.arange(w)[::-1]); ys = np.minimum(np.arange(h), np.arange(h)[::-1])
    d = np.minimum(xs[None, :], ys[:, None]).astype("float32")
    return Image.fromarray((np.clip(d / float(feather), 0, 1) * 255).astype("uint8"), "L")


# ---------------------------------------------------------------- detectors
ANIMALS = set(range(14, 24))     # COCO: bird cat dog horse sheep cow elephant bear zebra giraffe
PERSON = 0


class PoseDetector:
    """MediaPipe Pose (lite). people(image) -> [{"box": (x0, y0, x1, y1), "face": (cx, cy)}] in pixels."""
    name = "mediapipe:pose_landmarker_lite"

    def __init__(self, max_people=4):
        import mediapipe as mp                     # pinned in requirements.txt
        from engine import models
        self.mp = mp
        opts = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=models.path("pose_landmarker_lite.task")),
                                                     num_poses=max_people, min_pose_detection_confidence=0.5)
        self.det = mp.tasks.vision.PoseLandmarker.create_from_options(opts)

    def close(self):
        try: self.det.close()
        except Exception: pass

    def people(self, image):
        """Per person: "head", "torso" (shoulders and hips), "hand_l" / "hand_r", "body" (all keypoints from the shoulders
        down, no padding), "shoulders" (their width), "conf", and "box" (everything, padded)."""
        import numpy as np
        W, H = image.size
        res = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(image.convert("RGB")))))
        out = []
        for lm in res.pose_landmarks or []:
            ok = lambda p: (p.visibility or 0) >= 0.5 and -0.05 <= p.x <= 1.05 and -0.05 <= p.y <= 1.05
            pt = lambda p: (p.x * W, p.y * H)
            seen = [pt(p) for p in lm if ok(p)]
            if len(seen) < 4: continue
            box_of = lambda pts: (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)) if pts else None
            face_pts = [pt(p) for p in lm[:11] if ok(p)]                      # nose, eyes, ears, mouth
            hand_pts = [pt(p) for p in lm[15:23] if ok(p)]                    # wrists and fingers
            body = box_of([pt(p) for p in lm[11:] if ok(p)])                  # shoulders down
            head = face = None
            if face_pts:
                face = (sum(p[0] for p in face_pts) / len(face_pts), sum(p[1] for p in face_pts) / len(face_pts))
                size = max(max(p[0] for p in face_pts) - min(p[0] for p in face_pts), 0.04 * H)   # about ear to ear
                head = clip_box((face[0] - 0.8 * size, face[1] - 1.1 * size, face[0] + 0.8 * size, face[1] + 0.9 * size), W, H)   # landmarks stop at the eyes: add hair and chin
            grow = lambda b: clip_box((b[0] - 0.02 * W, b[1] - 0.02 * H, b[2] + 0.02 * W, b[3] + 0.02 * H), W, H) if b else None
            hands = grow(box_of(hand_pts))
            hand_l = grow(box_of([pt(lm[i]) for i in (15, 17, 19, 21) if ok(lm[i])])); hand_r = grow(box_of([pt(lm[i]) for i in (16, 18, 20, 22) if ok(lm[i])]))
            torso = clip_box(box_of([pt(lm[i]) for i in (11, 12, 23, 24) if ok(lm[i])]), W, H)
            sh = [pt(p) for p in lm[11:13] if ok(p)]
            shoulders = abs(sh[0][0] - sh[1][0]) if len(sh) == 2 else ((body[2] - body[0]) if body else 0.0)
            vis = sorted(((p.visibility or 0) for p in lm), reverse=True)[:8]
            full = union([head, hands, body]); pad = 0.06 * (full[2] - full[0])
            box = clip_box((full[0] - pad, full[1], full[2] + pad, full[3] + 0.02 * H), W, H)
            if box: out.append({"box": box, "face": face, "head": head, "hands": hands, "body": clip_box(body, W, H), "torso": torso, "hand_l": hand_l, "hand_r": hand_r,
                                    "shoulders": shoulders, "conf": sum(vis) / len(vis)})
        return out


class YoloDetector:
    """YOLOv8n through onnxruntime. objects(image) -> [{"box", "cls", "conf"}] in pixels (COCO classes)."""
    name = "yolov8n:onnx"
    WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "yolov8n.onnx")

    def __init__(self):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(self.WEIGHTS, providers=["CPUExecutionProvider"]); self.inp = self.sess.get_inputs()[0].name

    def objects(self, image, conf=0.3, iou=0.5):
        import numpy as np
        from PIL import Image
        W, H = image.size; k = 640 / max(W, H); nw, nh = round(W * k), round(H * k)
        canvas = Image.new("RGB", (640, 640), (114, 114, 114)); px, py = (640 - nw) // 2, (640 - nh) // 2
        canvas.paste(image.convert("RGB").resize((nw, nh), Image.BILINEAR), (px, py))
        x = (np.asarray(canvas, dtype="float32") / 255.0).transpose(2, 0, 1)[None]
        pred = self.sess.run(None, {self.inp: x})[0][0].T                 # 8400 x 84: cx cy w h + 80 class scores
        cls = pred[:, 4:].argmax(1); score = pred[:, 4:].max(1); keep = score >= conf
        pred, cls, score = pred[keep], cls[keep], score[keep]
        b = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2, pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2], 1)
        b = (b - np.array([px, py, px, py])) / k
        out = []
        for i in score.argsort()[::-1]:                                   # greedy non-maximum suppression, per class
            bi = b[i]; dup = False
            for o in out:
                if o["cls"] != int(cls[i]): continue
                ob = o["raw"]; iw = min(bi[2], ob[2]) - max(bi[0], ob[0]); ih = min(bi[3], ob[3]) - max(bi[1], ob[1])
                inter = max(0, iw) * max(0, ih); u = (bi[2] - bi[0]) * (bi[3] - bi[1]) + (ob[2] - ob[0]) * (ob[3] - ob[1]) - inter
                if u > 0 and inter / u > iou: dup = True; break
            box = clip_box(tuple(float(v) for v in bi), W, H)
            if not dup and box: out.append({"box": box, "raw": bi, "cls": int(cls[i]), "conf": float(score[i])})
        for o in out: o.pop("raw")
        return out


def saliency_box(frames, max_share=0.5, min_share=0.04, min_peak=5.0):
    """Fallback when no detector finds anything: the region that stands out (spectral-residual saliency, averaged over
    the frames). Returns a box in the frames' pixels, or None when nothing stands out (an empty, even frame)."""
    import numpy as np
    from PIL import Image
    if not frames: return None
    N = 64; acc = np.zeros((N, N), "float64")
    for f in frames:
        g = np.asarray(f.convert("L").resize((N, N), Image.BILINEAR), dtype="float64")
        F = np.fft.fft2(g); la = np.log(np.abs(F) + 1e-9); ph = np.angle(F)
        avg = sum(np.roll(np.roll(la, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
        s = np.abs(np.fft.ifft2(np.exp(la - avg + 1j * ph))) ** 2
        acc += s / (s.mean() + 1e-12)
    acc /= len(frames); acc[:2, :] = acc[-2:, :] = 0; acc[:, :2] = acc[:, -2:] = 0   # frame edges always light up: ignore them
    g = np.exp(-0.5 * (np.arange(-7, 8) / 2.5) ** 2); g /= g.sum()                    # small Gaussian, applied along rows then columns
    sm = np.apply_along_axis(lambda r: np.convolve(r, g, "same"), 1, acc); sm = np.apply_along_axis(lambda c: np.convolve(c, g, "same"), 0, sm)
    if sm.max() < min_peak * max(sm.mean(), 1e-9): return None                        # nothing stands out
    ys, xs = np.where(sm >= 0.35 * sm.max())
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    share = (x1 - x0) * (y1 - y0) / float(N * N)
    if share > max_share or share < min_share: return None                            # everything stands out, or only a speck (a lamp, a glint): no subject
    W, H = frames[0].size; mx, my = 0.04 * W, 0.04 * H
    return clip_box(tuple(float(v) for v in (x0 * W / N - mx, y0 * H / N - my, x1 * W / N + mx, y1 * H / N + my)), W, H)


class Detectors:
    """The chain: people -> animals -> objects -> saliency. Any part that cannot load is skipped."""
    def __init__(self, pose=True, yolo=True):
        self.pose = self.yolo = None
        if pose:
            try: self.pose = PoseDetector()
            except Exception as e: print("pose detector unavailable:", str(e)[:160])
        if yolo:
            try: self.yolo = YoloDetector()
            except Exception as e: print("object detector unavailable:", str(e)[:160])

    def close(self):
        if self.pose: self.pose.close()

    def people(self, image): return self.pose.people(image) if self.pose else []
    def objects(self, image): return self.yolo.objects(image) if self.yolo else []


def enough(hits, n, best=0.0, sure=1.0):
    """A subject is real if it is seen in two sampled frames, or once with high confidence (or once, if the shot only has one or two frames)."""
    return hits > 0 and (hits >= min(2, n) or best >= sure)


def sharpness(frame):
    """How crisp a frame is (variance of a Laplacian): motion-blurred frames score low."""
    import numpy as np
    g = np.asarray(frame.convert("L").resize((160, 90)), dtype="float64")
    return float((4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).var())


def person_regions(p, ww=None, wh=None):
    """(core, need, hands_kept) for one detected person, by priority: head, then torso, then hands.
    core: head and torso (SHOULDER_CROP of the shoulder width, split over both sides, may fall outside); the window must
    hold it. need: core plus what else fits a ww x wh window: both hands, or else the one hand that fits, then the legs."""
    if not any(k in p for k in ("head", "torso", "body")): return p["box"], p["box"], 2      # a plain box (no keypoints): keep all of it
    torso = p.get("torso") or p.get("body")
    if torso:
        t = SHOULDER_CROP / 2 * (p.get("shoulders") or (torso[2] - torso[0]))
        torso = (torso[0] + t, torso[1], torso[2] - t, torso[3]) if torso[2] - torso[0] > 2 * t else torso
    core = union([p.get("head"), torso]) or p["box"]
    fits = lambda b: ww is None or ((b[2] - b[0]) <= ww and (b[3] - b[1]) <= wh)
    hands = [h for h in (p.get("hand_l"), p.get("hand_r")) if h] if ("hand_l" in p or "hand_r" in p) else [h for h in (p.get("hands"),) if h]
    need, kept = core, 0
    if hands and fits(union([core] + hands)): need, kept = union([core] + hands), len(hands)
    else:
        one = [union([core, h]) for h in hands if fits(union([core, h]))]
        if one: need, kept = min(one, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])), 1          # one hand may be cropped
    if not hands: kept = 2                                                                    # no hands in shot: nothing was cropped
    body = p.get("body")
    if body and ww is not None:
        t = SHOULDER_CROP / 2 * (p.get("shoulders") or (body[2] - body[0])); legs = (body[0] + t, body[1], body[2] - t, body[3])
        if fits(union([need, legs])): need = union([need, legs])
    elif body: need = union([need, (body[0] + SHOULDER_CROP / 2 * (p.get("shoulders") or 0), body[1], body[2] - SHOULDER_CROP / 2 * (p.get("shoulders") or 0), body[3])])
    return core, need, kept


def inside(inner, outer, share=0.6):
    """True if at least `share` of box `inner` lies inside box `outer`."""
    if not inner or not outer: return False
    w = min(inner[2], outer[2]) - max(inner[0], outer[0]); h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    a = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return a > 0 and max(0, w) * max(0, h) / a >= share


def weighted_centre(items):
    """items: [(box, weight)] -> centre leaning toward the heavily weighted (clearest) boxes."""
    tot = sum(w for _, w in items)
    if not tot: return None
    return (sum((b[0] + b[2]) / 2 * w for b, w in items) / tot, sum((b[1] + b[3]) / 2 * w for b, w in items) / tot)


def plausible(p):
    """Drop poses that cannot be a real person: head below the body (seen on low-angle and blurred shots)."""
    head, body = p.get("head"), p.get("body")
    return not (head and body and (head[1] + head[3]) / 2 > (body[1] + body[3]) / 2)


NOTHING = {"subject": None, "keep": None, "frames": [], "com": None, "centre": None, "kind": None, "hits": 0, "hands_kept": 2, "force_fit": False}


def find_subject(frames, W, H, det):
    """Subject of one shot, in source pixels: {"subject" (everything to hold in view, over the whole shot), "keep" (heads
    and torsos), "frames" ([{"need", "core"}] per sample, None where nothing was found), "com", "centre", "kind", "hits",
    "hands_kept", "force_fit"}. subject is None if nothing is found."""
    n = len(frames)
    if not n: return dict(NOTHING)
    k = W / frames[0].size[0]; fw, fh = frames[0].size; fa = fw * fh
    ww, wh = window_size(W, H); ww, wh = ww / k, wh / k                                      # the window, in sampled-frame pixels
    up = lambda b: (b[0] * k, b[1] * k, b[2] * k, b[3] * k) if b else None
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    fits = lambda b: (b[2] - b[0]) <= ww and (b[3] - b[1]) <= wh
    sharp = [sharpness(f) for f in frames]; top = max(sharp) or 1.0; sharp = [0.15 + 0.85 * v / top for v in sharp]
    objs_per = [det.objects(f) for f in frames] if det is not None and hasattr(det, "objects") else [[] for _ in frames]
    pose_per = [det.people(f) for f in frames] if det is not None and hasattr(det, "people") else [[] for _ in frames]
    pose_per = [[p for p in ps if plausible(p)] for ps in pose_per]

    def out(per, kind, hits, aims, force=False, hands=2):
        needs = [f["need"] for f in per if f["need"]]; cores = [f["core"] for f in per if f["core"]]
        return {"subject": up(union(needs)), "keep": up(union(cores)),
                "frames": [{"need": up(f["need"]), "core": up(f["core"]), "full": up(f.get("full") or f["need"]), "estimated": bool(f.get("estimated"))} for f in per],
                "com": up2(centre_of_mass(needs), k), "centre": up2(weighted_centre(aims), k), "kind": kind, "hits": hits, "hands_kept": hands, "force_fit": force}

    # ---- people: the region comes from pose keypoints; YOLO only says that someone is there
    per, aims, best, hands = [], [], 0.0, 2
    for ps, s in zip(pose_per, sharp):
        regs = [person_regions(p, ww, wh) for p in ps]
        for p, (core, need, kept) in zip(ps, regs):
            c = p.get("conf", 1.0); best = max(best, c); aims.append((need, c * s)); hands = min(hands, kept)
        core = union([r[0] for r in regs]); need = union([r[1] for r in regs])
        if need and not fits(need) and core and fits(core): need = core                       # several people: hold heads and torsos first
        per.append({"need": need, "core": core, "full": union([need] + [p.get("body") for p in ps])})
    pose_hits = sum(1 for f in per if f["need"])
    have_pose = enough(pose_hits, n, best, SURE_POSE)
    all_needs = [f["need"] for f in per if f["need"]]; region = union(all_needs) if have_pose else None
    extra, yolo_hits, ybest = [[] for _ in frames], 0, 0.0          # people YOLO sees where there are no keypoints
    for i, (objs, s) in enumerate(zip(objs_per, sharp)):
        mine = [o for o in objs if o["cls"] == PERSON and o["conf"] >= 0.5 and not (have_pose and (inside(o["box"], region) or any(inside(nb, o["box"], 0.5) for nb in all_needs)))]
        if mine: yolo_hits += 1
        for o in mine: extra[i].append(o["box"]); aims.append((o["box"], o["conf"] * s)); ybest = max(ybest, o["conf"])
    if not enough(yolo_hits, n, ybest, SURE_OBJECT): extra = [[] for _ in frames]
    if have_pose or any(extra):
        if not have_pose: per = [{"need": None, "core": None, "full": None} for _ in frames]
        else:
            for i, objs in enumerate(objs_per):       # keypoints dropped out in this frame but YOLO still sees the person: estimate head and torso from its box, so the window can follow
                if per[i]["need"]: continue
                same = [o for o in objs if o["cls"] == PERSON and o["conf"] >= 0.5 and (inside(o["box"], region) or any(inside(nb, o["box"], 0.5) for nb in all_needs))]
                if same:
                    b = max(same, key=lambda o: o["conf"])["box"]; cx = (b[0] + b[2]) / 2; hw = min(0.25 * (b[2] - b[0]), 0.48 * ww)
                    est = (cx - hw, b[1], cx + hw, b[1] + min(0.62 * (b[3] - b[1]), 0.98 * wh))
                    per[i] = {"need": est, "core": est, "full": b, "estimated": True}
        per = [{**f, "need": union([f["need"]] + e), "core": union([f["core"]] + e), "full": union([f.get("full")] + e)} for f, e in zip(per, extra)]
        return out(per, "person", max(pose_hits if have_pose else 0, yolo_hits if any(extra) else 0), aims, force=any(extra), hands=hands)   # no keypoints for someone: show them whole

    # ---- animals, then the one most prominent object per frame
    box_per = lambda picks: [{"need": union([o["box"] for o in ps]), "core": union([o["box"] for o in ps])} for ps in picks]
    picks = [[o for o in objs if o["cls"] in ANIMALS and o["conf"] >= 0.3] for objs in objs_per]
    a_hits = sum(1 for ps in picks if ps)
    if enough(a_hits, n, max([o["conf"] for ps in picks for o in ps], default=0), SURE_OBJECT):
        return out(box_per(picks), "animal", a_hits, [(o["box"], o["conf"] * s) for ps, s in zip(picks, sharp) for o in ps])
    centred = lambda b: 1 - 0.3 * min(1.0, abs((b[0] + b[2]) / 2 - fw / 2) / (fw / 2))   # between equals, the hero is the one nearer the middle
    picks = []
    for objs in objs_per:
        c = [o for o in objs if o["cls"] != PERSON and o["cls"] not in ANIMALS and o["conf"] >= 0.4]
        picks.append([max(c, key=lambda o: o["conf"] * area(o["box"]) ** 0.5 * centred(o["box"]))] if c else [])
    o_hits = sum(1 for ps in picks if ps)
    if enough(o_hits, n, max([o["conf"] for ps in picks for o in ps], default=0), SURE_OBJECT):
        big = any(area(o["box"]) > BIG_OBJECT * fa for ps in picks for o in ps)           # it fills the frame: it is the subject, show it whole
        return out(box_per(picks), "object", o_hits, [(o["box"], o["conf"] * s) for ps, s in zip(picks, sharp) for o in ps], force=big)

    s = saliency_box(frames)
    if s: return out([{"need": s, "core": s} for _ in frames], "salient", n, [])
    return dict(NOTHING)


def extend(path, duration, max_x, max_y):
    """Carry the path's first and last slope out to the very start and end of the shot, so a moving subject is also
    covered in the instants before the first sample and after the last."""
    if len(path) < 2: return path
    def beyond(a, b, t):
        k = (t - a[0]) / max(1e-6, b[0] - a[0])
        return (round(t, 3), round(clamp(a[1] + (b[1] - a[1]) * k, 0, max_x), 2), round(clamp(a[2] + (b[2] - a[2]) * k, 0, max_y), 2))
    out = list(path)
    if path[0][0] > 0.001: out.insert(0, beyond(path[0], path[1], 0.0))
    if duration and duration - path[-1][0] > 0.001: out.append(beyond(path[-2], path[-1], duration))
    return out


def plan_shot(W, H, found, times, duration=None, wide="fit"):
    """The plan for one shot. A subject that fits the window in every frame gets a crop that follows it; one that is
    too wide gets fit (or, with wide="pan", a sideways pan), one that is too tall a pan, and nothing found the blur.
    times: seconds of each sample."""
    if not found.get("subject"): return plan(W, H, None)
    ww, wh = window_size(W, H); per = found.get("frames") or []
    cores = [f["core"] for f in per if f["core"]]; fulls = [f.get("full") or f["core"] for f in per if f["core"]]
    is_wide = any(c[2] - c[0] > ww + 1 for c in cores)
    tall = any(b[3] - b[1] > wh + 1 for b in fulls)                   # head to feet does not fit: pan over the whole body
    if wide == "pan" and is_wide and not tall and not found.get("force_fit") and per:
        p = plan_sideways(W, H, found["subject"], found.get("com"), found.get("keep"))
        if p: return p
    if found.get("force_fit") or is_wide or tall or not per:
        if tall and not is_wide and not found.get("force_fit"):          # pan: judge the width by what must stay, not by the path the subject walks
            whole = union(fulls); cx = (whole[0] + whole[2]) / 2; half = min(ww, max(c[2] - c[0] for c in cores)) / 2
            p = plan(W, H, (cx - half, whole[1], cx + half, whole[3]), found.get("com"), found.get("centre"), False, found.get("keep"))
            xp = pan_x_path(per, times, W, ww, wh, duration) if p["mode"] == "pan" else None
            if xp: p["x_path"] = xp; p["crop"] = (xp[0][1],) + tuple(p["crop"][1:])     # the window also follows the subject sideways
            return p
        return plan(W, H, found["subject"], found.get("com"), found.get("centre"), found.get("force_fit") or is_wide, found.get("keep"))
    needs = [f["need"] if (f["need"] and f["need"][2] - f["need"][0] <= ww + 1 and f["need"][3] - f["need"][1] <= wh + 1) else f["core"] for f in per]
    pos = track(needs, W, H, ww, wh)
    path = extend([(round(t, 3), round(x, 2), round(y, 2)) for t, (x, y) in zip(times, pos)], duration, W - ww, H - wh)
    return {"mode": "crop", "crop": (path[0][1], path[0][2], ww, wh), "path": path}


def held(p, per, times):
    """(subject_visible, keep_visible): is each sample's region, and its head-and-torso core, inside the window at that moment?"""
    if "path" not in p and "x_path" not in p:
        v = visible(p); needs = [f["need"] for f in per if f["need"]]; cores = [f["core"] for f in per if f["core"]]
        return bool(needs) and contains(v, union(needs)), bool(cores) and contains(v, union(cores))
    ok_need = ok_core = True; _, _, w, h = p["crop"]; seen = False
    for f, t in zip(per, times):
        if not f["core"]: continue
        if "path" in p: x, y = path_at(p["path"], t); win = (x, y, x + w, y + h)
        else: x = path_at([(q[0], q[1], 0) for q in p["x_path"]], t)[0]; v = visible(p); win = (x, v[1], x + w, v[3])    # pan: this sample's x, the whole vertical sweep
        seen = True
        ok_core = ok_core and contains(win, f["core"]); ok_need = ok_need and contains(win, f["need"] or f["core"])
    return seen and ok_need, seen and ok_core


def up2(pt, k): return (pt[0] * k, pt[1] * k) if pt else None


# ---------------------------------------------------------------- reading the clip
def video_info(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "csv=p=0", src],
                         capture_output=True, text=True).stdout.split()
    w, h, fps = out[0].split(",")[:3]
    return int(w), int(h), fps, float(out[1]) if len(out) > 1 else 0.0


def sample(src, start=0.0, duration=None, step=STEP, width=640):
    """(frames, times): PIL frames every `step` seconds and the exact time of each, in seconds from `start`. The first is
    a little way in (so it is not a blend across a cut) and the last frame of the stretch is always included."""
    from PIL import Image
    lead = 0.05
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "info", "-ss", f"{start + lead:.3f}", "-i", src, *(["-t", f"{max(0.1, duration - lead):.3f}"] if duration else []),
                            "-vf", f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{step})',showinfo,scale={width}:-2", "-fps_mode", "passthrough", f"{d}/f%03d.jpg"],
                           capture_output=True, text=True, timeout=300)
        frames = [Image.open(os.path.join(d, f)).copy() for f in sorted(os.listdir(d))]
        times = [lead + float(t) for t in re.findall(r"pts_time:([0-9.]+(?:e[-+]?[0-9]+)?)", r.stderr)][:len(frames)]
        times += [times[-1] + step * (i + 1) for i in range(len(frames) - len(times))] if times else [lead + step * i for i in range(len(frames))]
        if duration and frames and duration - times[-1] > 0.15:      # also look at the very end, so the path covers the whole shot
            end = max(times[-1] + 0.05, duration - 0.04)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start + end:.3f}", "-i", src, "-frames:v", "1", "-vf", f"scale={width}:-2", f"{d}/end.jpg"], capture_output=True, timeout=120)
            if os.path.exists(f"{d}/end.jpg"): frames.append(Image.open(f"{d}/end.jpg").copy()); times.append(end)
    return frames, times


def sample_frames(src, start=0.0, duration=None, step=STEP, width=640): return sample(src, start, duration, step, width)[0]


def detect_cuts(src, start=0.0, duration=None, threshold=CUT_THRESHOLD):
    """Times (seconds from `start`) of hard cuts in a clip, from ffmpeg's scene-change score."""
    r = subprocess.run(["ffmpeg", "-loglevel", "info", "-ss", f"{start:.3f}", *(["-t", f"{duration:.3f}"] if duration else []), "-i", src,
                        "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-an", "-f", "null", "-"], capture_output=True, text=True, timeout=300)
    return [float(t) for t in re.findall(r"pts_time:([0-9.]+(?:e[-+]?[0-9]+)?)", r.stderr)]


# ---------------------------------------------------------------- the whole step
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]


def render_shot(seg, out, s, e, p, frames, fps, ow, oh, crf, work):
    d = e - s; graph = filtergraph(p, d, ow, oh); base = ["ffmpeg", "-y", "-loglevel", "error"]; clip = ["-ss", f"{s:.3f}", "-t", f"{d:.3f}", "-i", seg]
    if p["mode"] in ("crop", "pan"):
        cmd = base + clip + ["-an", "-vf", graph]
    else:
        still = frames[len(frames) // 2] if frames else sample_frames(seg, s, d)[0]      # one held frame for the whole shot
        bg, mask = os.path.join(work, "bg.png"), os.path.join(work, "mask.png")
        blurred_fill(still, ow, oh).save(bg); feather_mask(*sharp_size(p, ow, oh)).save(mask)
        cmd = base + ["-loop", "1", "-framerate", fps, "-i", bg] + clip + ["-loop", "1", "-framerate", fps, "-i", mask, "-an", "-filter_complex", graph, "-t", f"{d:.3f}"]
    r = subprocess.run(cmd + ENC + ["-crf", str(crf), "-r", fps, out], capture_output=True, text=True, timeout=600)
    if r.returncode or not os.path.exists(out): raise RuntimeError("reframe failed: " + r.stderr.strip()[-300:])
    return graph


def reframe(src, out, duration, detector, start=0.0, loop=False, crf=20, log=print, wide="fit"):
    """Cut `duration` seconds of `src` from `start` and write it reframed to 9:16, shot by shot. Returns what was done.
    The picture is resampled exactly once (crop window -> output size). wide: "fit" (default) shows a subject wider than the
    window whole over the blur; "pan" sweeps the window sideways over it instead."""
    with tempfile.TemporaryDirectory() as work:
        seg, t0, passes = src, start, 1
        W, H, fps, real = video_info(src)
        if loop and real and real - start < duration:   # too short: loop it first (same size, no resample), then work on that
            seg = os.path.join(work, "seg.mp4"); t0 = 0.0; passes = 2
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-ss", f"{start:.2f}", "-i", src, "-t", f"{duration:.2f}", "-an",
                                *ENC, "-crf", "14", seg], capture_output=True, text=True, timeout=600)
            if r.returncode or not os.path.exists(seg): raise RuntimeError("reframe failed: " + r.stderr.strip()[-300:])
        elif real: duration = min(duration, max(0.1, real - start))
        ow, oh = out_size(W, H)
        shots = shots_from_cuts(detect_cuts(seg, t0, duration), duration); done = []; parts = []
        for k, (s, e) in enumerate(shots):
            frames, times = sample(seg, t0 + s, e - s)
            found = find_subject(frames, W, H, detector)
            p = plan_shot(W, H, found, times, e - s, wide)
            part = out if len(shots) == 1 else os.path.join(work, f"shot{k:02d}.mp4")
            graph = render_shot(seg, part, t0 + s, t0 + e, p, frames, fps, ow, oh, crf, work); parts.append(part)
            sub = clip_box(found["subject"], W, H); keep = clip_box(found["keep"], W, H)
            weak = bool(sub) and found["hits"] < len(frames) / 2          # the subject was only found in under half the frames
            if weak: log(f"weak detection: {found['kind']} found in {found['hits']} of {len(frames)} frames ({s:.1f}-{e:.1f} s of {os.path.basename(src)})")
            sub_ok, keep_ok = held(p, found["frames"], times)
            moved = max((abs(q[1] - p["path"][0][1]) + abs(q[2] - p["path"][0][2]) for q in p.get("path", [])), default=0) > 2
            done.append({"start": round(s, 2), "end": round(e, 2), "mode": p["mode"], "found": found["kind"], "crop": [round(v) for v in p["crop"]],
                         **({"y_end": round(p["y_end"])} if "y_end" in p else {}),
                         **({"x_end": round(p["x_end"])} if "x_end" in p else {}),
                         **({"x_path": [[q[0], round(q[1])] for q in p["x_path"]]} if "x_path" in p else {}),
                         **({"path": [[q[0], round(q[1]), round(q[2])] for q in p["path"]], "tracked": moved} if "path" in p else {}),
                         "hands_kept": found["hands_kept"],
                         "frames": len(frames), "frames_with_subject": found["hits"], "weak_detection": weak, "subject": [round(v) for v in sub] if sub else None,
                         "subject_visible": sub_ok, "keep": [round(v) for v in keep] if keep else None, "keep_visible": keep_ok,
                         "resamples": graph.count("scale=")})
        if len(parts) > 1:                         # same size, frame rate and encoder for every shot: join without re-encoding
            lst = os.path.join(work, "list.txt")
            with open(lst, "w") as fh: fh.write("".join(f"file '{p}'\n" for p in parts))
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], capture_output=True, text=True)
            if r.returncode: raise RuntimeError("joining shots failed: " + r.stderr.strip()[-300:])
    main = max(done, key=lambda x: x["end"] - x["start"])
    return native({"mode": main["mode"], "found": main["found"], "crop": main["crop"], "subject": main["subject"], "source": [W, H], "out": [ow, oh], "fps": fps,
                   "subject_visible": all(x["subject_visible"] for x in done), "keep_visible": all(x["keep_visible"] for x in done),
                   "weak_detection": any(x["weak_detection"] for x in done), "resamples": max(x["resamples"] for x in done), "encodes": passes, "shots": done})


def black_bars(path, at=None):
    """True if any edge of a frame of `path` is a black bar (a full row or column that is almost black)."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *(["-ss", f"{at:.2f}"] if at else []), "-i", path, "-frames:v", "1", f"{d}/f.png"], capture_output=True)
        im = Image.open(f"{d}/f.png").convert("L")
    W, H = im.size
    edges = [im.crop((0, 0, W, 8)), im.crop((0, H - 8, W, H)), im.crop((0, 0, 8, H)), im.crop((W - 8, 0, W, H))]
    return any(max(e.getextrema()) < 16 for e in edges)


def reframe_in_place(path, detector):
    """Reframe a delivered clip (e.g. from the grabber on your PC) where it lies."""
    d = video_info(path)[3]
    if d <= 0: return None
    tmp = path + ".reframed.mp4"; info = reframe(path, tmp, d, detector); os.replace(tmp, path)
    return info


_shared = []


def detector():
    """One shared detector chain per process."""
    if not _shared:
        import atexit
        _shared.append(Detectors()); atexit.register(_shared[0].close)
    return _shared[0]
