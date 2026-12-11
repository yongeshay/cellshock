"""Vision confirmation of the CUT clip. CLIP picks the best-scoring clip at or above the threshold and it is cut (9:16, silent). Then ONE image call
shows 3 frames of the cut file to the vision model (blind: the prompt never holds the shot's target or subject) and gets back, per frame, what is
visible AND where a watermark is; ONE text-only judge call compares those descriptions with the shot's subject and target. The clip is kept when the subject
is clearly visible in at least 2 of the 3 frames AND the watermark rule holds (engine/watermark.py: above 0.7 confidence rejects, except a static mark
wholly inside the outer 15%, which is zoom-cropped out of the cut). Rejections share one cap of 3 in a row per beat (see retrieval.match).
The model is reached through engine/vision.py (Claude only; Haiku, role "classify"); a call that fails keeps the clip and QA warns.
The single-frame detect/inspect functions remain for the `confirm` stage's older fixtures and the unit tests of the verdict maths."""
import json, os, re, time
from engine import watermark as WM
from engine.watermark import jpeg, vision   # noqa: F401
from engine.vision import VisionUnavailable
from engine import usage

CONFIRM = 0.6
PROMPT_SINGLE = ("This is one frame from a stock video clip. The shot should show: \"{target}\". "
          "{focus} "
          "First decide subject_visible: \"clearly\" = the subject itself is plainly in the frame (setting details may differ); "
          "\"partly\" = the subject is small, cut off, blurred or hard to tell; \"no\" = the subject is absent, only related scenery. "
          "Reply with JSON only: {{\"subject_visible\": \"clearly\" or \"partly\" or \"no\", \"score\": 0 to 1, \"seen\": \"a few words: what the frame actually shows\"}}.")
FOCUS = ("The score is mainly about the SUBJECT (\"{subject}\") being clearly visible. "
         "If the subject is clearly visible and roughly doing what the target says, score 0.8 to 1, even if setting details in the target "
         "(the weather, the background, the exact place) are not visible. If the subject is visible but small, partly hidden or unclear, score about 0.5 to 0.7. "
         "If the subject is missing and the frame shows only related scenery (an empty road without the car, a tree without the bird, a lab bench without the microscope), score 0 to 0.2.")
FOCUS_DEFAULT = ("The score is mainly about the main subject named in the target being clearly visible. "
                 "If that subject is clearly visible and roughly doing what the target says, score 0.8 to 1, even if setting details in the target "
                 "(the weather, the background, the exact place) are not visible. If the subject is visible but small, partly hidden or unclear, score about 0.5 to 0.7. "
                 "If the subject is missing and the frame shows only related scenery (an empty road without the car, a tree without the bird, a lab bench without the microscope), score 0 to 0.2.")


def prompt(target, subject=None):
    """The old single-call prompt (frame plus target); kept as the fallback when no text judge is given."""
    subject = (subject or "").strip()
    return PROMPT_SINGLE.format(target=target, focus=FOCUS.format(subject=subject) if subject else FOCUS_DEFAULT)


RETRY_WAIT = 10   # seconds before each of the two calls is asked once more; skipped when env BRAIN_NO_RETRY is set (tests set this to 0)
BLIND = ("Describe what this frame from a stock video shows. List the main visible things (objects, animals, people, vehicles, structures, landscape) "
         "in order of how prominent they are, and the main action. Only list what is actually visible; do not guess what might be off screen. "
         "Reply with JSON only: {\"things\": [\"...\"], \"action\": \"...\", \"seen\": \"one short sentence\"}.")
JUDGE = ("A stock video frame was described by someone who did not know what it was for. Description of the frame:\n"
         "things (most prominent first): {things}\naction: {action}\nsummary: {seen}\n\n"
         "The shot should show: \"{target}\". {focus}\n"
         "Decide subject_visible from the description only: \"clearly\" = the subject itself is listed among the visible things (synonyms count: \"train\" for locomotive, "
         "\"sea\" or \"ocean\" with waves, but only when the subject itself is listed); \"partly\" = the subject is listed but small, cut off, blurred or hard to tell; "
         "\"no\" = the subject is not listed, only related scenery. "
         "Reply with JSON only: {{\"subject_visible\": \"clearly\" or \"partly\" or \"no\", \"score\": 0 to 1}}.")


def blind_prompt(): return BLIND


def judge_prompt(desc, target, subject=None):
    subject = (subject or "").strip()
    things = ", ".join(str(t) for t in desc.get("things") or []) or "(nothing listed)"
    return JUDGE.replace("{things}", things).replace("{action}", str(desc.get("action") or "")).replace("{seen}", str(desc.get("seen") or "")).replace(
        "{target}", target).replace("{focus}", FOCUS.format(subject=subject) if subject else FOCUS_DEFAULT).replace("{{", "{").replace("}}", "}")


def _json(reply):
    """A model reply as a dict: first balanced {...} object (also inside ```json fences). Raises ValueError("reply had no JSON object: ...") when there is none."""
    if isinstance(reply, dict): return reply
    from engine.providers.brain.openai_compat import first_json_object
    return first_json_object(reply if isinstance(reply, str) else str(reply))


def _twice(fn):
    """fn(), and once more after RETRY_WAIT seconds when it fails (no wait when BRAIN_NO_RETRY is set or RETRY_WAIT is 0)."""
    try: return fn()
    except VisionUnavailable: raise
    except Exception:
        if os.environ.get("BRAIN_NO_RETRY"): raise
        if RETRY_WAIT: time.sleep(RETRY_WAIT)
        return fn()


def parse(reply):
    """The model's answer as {score, raw_score, subject_visible, seen}. The score is anchored to the categorical subject_visible answer:
    clearly -> at least 0.8, partly -> as given, no -> at most 0.2, missing/unknown -> as given. A reply that cannot be read raises ValueError."""
    d = _json(reply)
    if d.get("score") is None: raise ValueError("no score in reply")
    raw = max(0.0, min(1.0, float(d["score"])))
    cat = str(d.get("subject_visible") or "").strip().lower()
    cat = cat if cat in ("clearly", "partly", "no") else None
    score = max(raw, 0.8) if cat == "clearly" else min(raw, 0.2) if cat == "no" else raw
    return {"score": round(score, 3), "raw_score": round(raw, 3), "subject_visible": cat, "seen": str(d.get("seen") or "")[:80]}


def decide(res):
    """ok at CONFIRM or above, else reject. A result with an error cannot be judged: ok (the clip is kept)."""
    if not res or "error" in res: return "ok"
    return "ok" if res.get("score", 0) >= CONFIRM else "reject"


def detect_single(look, frame, target, subject=None):
    """Fallback (no judge): one call shows the model the frame together with the target. Primes the model; prefer detect with a judge."""
    if frame is None: return {"error": "no frame"}
    try: return parse(look(prompt(target, subject), [jpeg(frame)]))
    except (Exception, SystemExit) as e: return {"error": str(e)[:160]}


def detect(look, frame, target, subject=None, judge=None):
    """Two steps, so the image step never sees the target. 1) look(BLIND, [jpeg]) describes the frame blind; 2) judge(prompt) -> reply text compares the
    description with the shot's subject and target. Returns {score, raw_score, subject_visible, seen, things} or {"error": ...}. Each call is retried once.
    With judge None: the old single-call check (detect_single)."""
    if judge is None: return detect_single(look, frame, target, subject)
    if frame is None: return {"error": "no frame"}
    try:
        img = jpeg(frame)
        def blind():
            d = _json(look(blind_prompt(), [img]))
            if not isinstance(d, dict): raise ValueError("no description in reply")
            return d
        desc = _twice(blind)
        res = _twice(lambda: parse(judge(judge_prompt(desc, target, subject))))
        things = [str(t)[:60] for t in (desc.get("things") or [])][:8]
        return {**res, "seen": str(desc.get("seen") or res["seen"])[:80], "things": things}
    except (Exception, SystemExit) as e: return {"error": str(e)[:160]}


def inspect(look, frame, target, subject=None, judge=None):
    """Detection plus the decision, as stored on a candidate: {score, seen, things, action} or {error, action: "ok"}."""
    res = detect(look, frame, target, subject, judge)
    return {**res, "action": decide(res)}


CLIP_PROMPT = ("These are {n} frames from one video clip, in order. For EACH frame do two things. "
               "1) List the main visible things (objects, animals, people, vehicles, structures, landscape) in order of how prominent they are. "
               "Only list what is actually visible in that frame; do not guess what might be off screen. "
               "2) Say whether a watermark is burned into the picture: a logo, a channel or app mark (for example TikTok, a TV station, a stock-footage library), "
               "a username or other overlaid text that is not part of the filmed scene. Signs, labels and writing that exist in the real scene are NOT watermarks. "
               "Give its box as [x0, y0, x1, y1], fractions of the frame width and height with (0, 0) at the top left, or null when that frame has none. "
               "Reply with JSON only: {{\"frames\": [{{\"things\": [\"...\"], \"seen\": \"one short sentence\", \"watermark\": [x0, y0, x1, y1] or null}}], "
               "\"watermark_present\": true or false, \"watermark_confidence\": 0 to 1 (how sure you are that a watermark is present), \"watermark_what\": \"a few words\"}} "
               "with exactly {n} entries in frames, one per frame, in order.")
JUDGE_CLIP = ("Frames of a stock video clip were described by someone who did not know what it was for. Description of each frame:\n{frames}\n\n"
              "The shot should show: \"{target}\". {focus}\n"
              "For EACH frame decide subject_visible from its description only: \"clearly\" = the subject itself is listed among the visible things (synonyms count); "
              "\"partly\" = listed but small, cut off, blurred or hard to tell; \"no\" = not listed, only related scenery. "
              "Reply with JSON only: {{\"frames\": [{{\"subject_visible\": \"clearly\" or \"partly\" or \"no\", \"score\": 0 to 1}}]}} with exactly {n} entries, in order.")
CLIP_MIN_OK = 2   # a cut clip is kept when at least this many of its frames score CONFIRM or more


def clip_prompt(n): return CLIP_PROMPT.replace("{{", "{").replace("}}", "}").replace("{n}", str(n))


def judge_clip_prompt(descs, target, subject=None):
    subject = (subject or "").strip()
    lines = "\n".join(f"frame {i + 1}: things (most prominent first): {', '.join(str(t) for t in d.get('things') or []) or '(nothing listed)'}; summary: {d.get('seen') or ''}"
                      for i, d in enumerate(descs))
    return JUDGE_CLIP.replace("{frames}", lines).replace("{target}", target).replace("{focus}", FOCUS.format(subject=subject) if subject else FOCUS_DEFAULT
                                                                                    ).replace("{{", "{").replace("}}", "}").replace("{n}", str(len(descs)))


def _frames_list(d, n, what):
    d = _json(d).get("frames")
    if not isinstance(d, list) or len(d) != n or not all(isinstance(x, dict) for x in d): raise ValueError(f"no per-frame {what} in reply")
    return d


FORMAT_LINE = "Reply with JSON only, exactly in the format asked, one entry per frame."


def _ask(call, parse):
    """call(extra) -> reply text, where extra is appended to the prompt; parse(reply) -> value, raising ValueError when the reply has no usable structure.
    A reply that does not parse is asked for once more with FORMAT_LINE appended. An API error (an exception from call) is retried once as before (_twice)
    and is not treated as a parse failure; a second parse failure raises its ValueError to the caller."""
    def once(extra): return parse(_twice(lambda: call(extra)))
    try: return once("")
    except ValueError: return once(" " + FORMAT_LINE)


def check_clip(vision, frames, target, subject=None):
    """The CUT clip (after reframing), 3 frames. ONE image call (vision.look) with all frames: per frame the blind description and the watermark box, plus
    the clip's watermark verdict. ONE text judge call (vision.judge): is the subject visible, per frame. A reply without the expected structure is asked
    once more with FORMAT_LINE appended (_ask). Returns
    {action: ok | crop | reject, reason, frames: [{score, raw_score, subject_visible, things, seen, watermark}], ok_frames, score (median),
     subject: ok | reject, watermark: {present, confidence, boxes, box, static, location, what, action, crop?, why?}, crop, provider, judge_provider}
    or, when a call fails (API errors are retried once; a reply that stays unparsed after the second try is an error too), {"error", "action": "ok"}
    (the clip is kept; QA warns)."""
    frames = [f for f in (frames or []) if f is not None]
    if not frames: return {"error": "no frame", "action": "ok"}
    n = len(frames); last = lambda k: (getattr(vision, "last", None) or {}).get(k)
    try:
        imgs = [jpeg(f) for f in frames]
        box = {}
        def seen():
            def parse_look(reply):
                d = _json(reply); return d, _frames_list(d, n, "description")
            with usage.purpose("cut_clip_describe"):   # blind description + watermark box: Haiku
                d, descs = _ask(lambda extra: vision.look(clip_prompt(n) + extra, imgs), parse_look)
            box["look"] = last("look"); box["d"] = d
            return descs
        descs = seen(); d = box["d"]; look_provider = box["look"]
        boxes = [x.get("watermark") for x in descs]
        present = d.get("watermark_present"); present = any(boxes) if present is None else (present is True or str(present).lower() == "true")
        wm = WM.parse({"present": present, "confidence": d.get("watermark_confidence"), "boxes": boxes, "what": d.get("watermark_what")}, n)
        def judged():
            def parse_verdict(reply): return [parse({**x, "seen": ""}) for x in _frames_list(reply, n, "verdict")]
            with usage.purpose("subject_judge"):   # subject check: Haiku
                r = _ask(lambda extra: vision.judge(judge_clip_prompt(descs, target, subject) + extra), parse_verdict)
            box["judge"] = last("judge"); return r
        out = []
        for r, x in zip(judged(), descs):
            r["seen"] = str(x.get("seen") or "")[:80]; r["things"] = [str(t)[:60] for t in (x.get("things") or [])][:8]; r["watermark"] = WM._box(x["watermark"]) if x.get("watermark") else None; out.append(r)
        ok = sum(1 for r in out if r["score"] >= CONFIRM); sc = sorted(r["score"] for r in out)
        med = sc[len(sc) // 2] if len(sc) % 2 else (sc[len(sc) // 2 - 1] + sc[len(sc) // 2]) / 2
        subject_ok = ok >= min(CLIP_MIN_OK, n); dec = WM.decide_clip(wm)
        action = "reject" if (not subject_ok or dec["action"] == "reject") else dec["action"]
        reason = "not confirmed after cut" if not subject_ok else ("watermark" if dec["action"] == "reject" else None)
        return {"action": action, "reason": reason, "frames": out, "ok_frames": ok, "score": round(med, 3), "subject": "ok" if subject_ok else "reject",
                "watermark": {**wm, **dec}, "crop": dec.get("crop") if action == "crop" else None, "provider": look_provider, "judge_provider": box.get("judge")}
    except (Exception, SystemExit) as e: return {"error": str(e)[:160], "action": "ok"}


def qa_check(retrieval):
    """QA warning when a chosen clip's vision check did not run or failed (read from the stored c["vision"]; no model call). None when every chosen clip was checked."""
    bad = []
    for b in sorted(retrieval or {}, key=int):
        r = retrieval[b]; win = next((c for c in r.get("candidates", []) if c["id"] == r.get("chosen")), None)
        if not win: continue
        v = win.get("vision")
        if not v: bad.append((int(b), "no vision check was made"))
        elif v.get("error"): bad.append((int(b), v["error"]))
        elif v.get("unchecked"): bad.append((int(b), v["unchecked"]))
    if not bad: return None
    nomodel = all("no vision model" in m for _, m in bad)
    return {"name": "Footage confirmation", "level": "warning", "pass": False, "unconfirmed": [b for b, _ in bad],
            "detail": (f"No vision model could look: {len(bad)} clip(s) were chosen by CLIP score alone (not checked for subject or watermark): beat " if nomodel
                       else f"Could not confirm {len(bad)} clip(s) show their shot: beat ") + ", ".join(str(b + 1) for b, _ in bad) + f" ({bad[0][1]})"}
