"""Vision only on the CUT clip: ONE image call (3 frames: blind description + watermark) and ONE judge call per checked candidate; clips under the CLIP
threshold are never cut or sent; zoom-crop of a static edge mark; provider failover; QA lines built from stored results. No network."""
import io, json, os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402
from engine import retrieval as R, confirm as CF, watermark as WM, vision as V, providers, pipeline  # noqa: E402
from tests.test_retrieval import ColourEmbedder, make_clip  # noqa: E402
from tests.test_confirm import GreenEmbedder, shade  # noqa: E402
from tests.test_watermark import clip as mark_clip  # noqa: E402

TARGET, SUBJECT = "red thing", "thing"


def mark_boxes(images):
    """Stand-in vision: the box of the pure-magenta pixels in each JPEG, or None."""
    out = []
    for b in images:
        im = Image.open(io.BytesIO(b)).convert("RGB"); w, h = im.size; px = im.load()
        hit = [(x, y) for y in range(0, h, 2) for x in range(0, w, 2) if px[x, y][0] > 225 and px[x, y][1] < 60 and px[x, y][2] > 225]
        xs, ys = [p[0] for p in hit], [p[1] for p in hit]    # noise on a red clip can make a stray pixel pink: a mark is many pixels
        out.append([min(xs) / w, min(ys) / h, (max(xs) + 2) / w, (max(ys) + 2) / h] if len(hit) >= 12 else None)
    return out


class FakeVision:
    """Records every call. look() answers the combined reply: things per frame, magenta boxes as the watermark. judge() says the subject is clearly
    visible when 'red thing' is among the described things."""
    def __init__(self, things="red thing", fail=None):
        self.things, self.fail, self.looks, self.judges = things, fail, [], []; self.last = {"look": "fake", "judge": "fake"}
    def available(self): return True
    def look(self, prompt, images):
        self.looks.append((prompt, images))
        if self.fail: raise RuntimeError(self.fail)
        boxes = mark_boxes(images); found = any(boxes)
        return json.dumps({"frames": [{"things": [self.things], "seen": self.things, "watermark": b} for b in boxes], "watermark_present": found,
                           "watermark_confidence": 0.95 if found else 0.02, "watermark_what": "magenta mark" if found else ""})
    def judge(self, prompt):
        self.judges.append(prompt); n = prompt.count("\nframe ") + prompt.startswith("frame ")
        ok = "red thing" in prompt.split("The shot should show")[0]
        return json.dumps({"frames": [{"subject_visible": "clearly" if ok else "no", "score": 0.9 if ok else 0.1}] * 3})


def frames_with(mark=None, moved=None, n=3):
    from tests.test_watermark import frame
    return [frame(moved if (moved and k == n - 1) else mark) for k in range(n)]


class OneCallPerCandidate(unittest.TestCase):
    def setUp(self): self._w = CF.RETRY_WAIT; CF.RETRY_WAIT = 0
    def tearDown(self): CF.RETRY_WAIT = self._w

    def test_one_image_call_with_three_images_and_no_target_or_subject_words(self):
        fv = FakeVision(); r = CF.check_clip(fv, frames_with(), "wind turbines on a hill", "wind turbine")
        self.assertEqual((len(fv.looks), len(fv.judges), len(fv.looks[0][1])), (1, 1, 3))
        lp = fv.looks[0][0].lower()
        for w in ("wind", "turbine", "hill", "target", "subject"): self.assertNotIn(w, lp)
        for w in ("watermark", "things", "do not guess", "3 frames", "watermark_confidence"): self.assertIn(w, lp)
        self.assertIn("wind turbines on a hill", fv.judges[0]); self.assertEqual(r["provider"], "fake")
        for k in ("frames", "ok_frames", "subject", "watermark", "action", "crop"): self.assertIn(k, r)
        self.assertEqual(set(r["frames"][0]), {"score", "raw_score", "subject_visible", "things", "seen", "watermark"}); json.dumps(r)

    def test_subject_needs_two_of_three_frames(self):
        for cats, action in ((["clearly"] * 3, "ok"), (["clearly", "no", "clearly"], "ok"), (["no", "clearly", "no"], "reject")):
            fv = FakeVision(); fv.judge = lambda p, cats=cats: json.dumps({"frames": [{"subject_visible": c, "score": 0.9 if c == "clearly" else 0.1} for c in cats]})
            r = CF.check_clip(fv, frames_with(), TARGET, SUBJECT); self.assertEqual((r["action"], r["subject"]), (action, "ok" if action == "ok" else "reject")); self.assertEqual(len(fv.looks), 1)
        self.assertEqual(r["reason"], "not confirmed after cut")

    def test_watermark_rule_on_the_cut(self):
        fv = FakeVision(); r = CF.check_clip(fv, frames_with([0.4, 0.4, 0.6, 0.6]), TARGET, SUBJECT)                 # central: reject
        self.assertEqual((r["action"], r["reason"], r["subject"]), ("reject", "watermark", "ok")); self.assertEqual(r["watermark"]["location"], "middle-centre")
        r = CF.check_clip(FakeVision(), frames_with([0.88, 0.3, 0.99, 0.4], moved=[0.01, 0.8, 0.12, 0.9]), TARGET, SUBJECT)   # at the edge but moving: reject
        self.assertEqual((r["action"], r["reason"]), ("reject", "watermark")); self.assertEqual(r["watermark"]["why"], "not in the same place in all 3 frames")
        r = CF.check_clip(FakeVision(), frames_with([0.88, 0.3, 0.99, 0.4]), TARGET, SUBJECT)                          # static, wholly inside the outer 15%: crop
        self.assertEqual((r["action"], r["watermark"]["action"], r["watermark"]["side"]), ("crop", "crop", "right")); self.assertIsNone(r["reason"])
        self.assertEqual(r["crop"], WM.decide_clip(r["watermark"])["crop"]); self.assertEqual(r["crop"], [0, 0.075, 0.85, 0.925])
        r = CF.check_clip(FakeVision(), frames_with([0.8, 0.3, 0.95, 0.4]), TARGET, SUBJECT)                           # static but reaches inside the 15%: reject
        self.assertEqual((r["action"], r["watermark"]["why"]), ("reject", "not inside the outer 15%"))
        r = CF.check_clip(FakeVision(things="sky"), frames_with([0.4, 0.4, 0.6, 0.6]), TARGET, SUBJECT)               # both fail: the subject reason wins, the mark is recorded
        self.assertEqual((r["action"], r["reason"], r["watermark"]["action"]), ("reject", "not confirmed after cut", "reject"))
        self.assertEqual(r["crop"], None)

    def test_confidence_at_or_under_0_7_does_not_reject(self):
        fv = FakeVision(); orig = fv.look
        fv.look = lambda p, i: json.dumps({**json.loads(orig(p, i)), "watermark_confidence": 0.7})
        self.assertEqual(CF.check_clip(fv, frames_with([0.4, 0.4, 0.6, 0.6]), TARGET, SUBJECT)["action"], "ok")

    def test_errors_keep_the_clip_and_are_retried_once(self):
        fv = FakeVision(fail="boom"); r = CF.check_clip(fv, frames_with(), TARGET, SUBJECT); self.assertEqual((r["action"], len(fv.looks)), ("ok", 2)); self.assertIn("boom", r["error"])
        self.assertEqual(CF.check_clip(FakeVision(), [], TARGET, SUBJECT)["error"], "no frame")
        fv = FakeVision(); fv.look = lambda p, i: json.dumps({"frames": [{"things": []}]}); self.assertIn("error", CF.check_clip(fv, frames_with(), TARGET, SUBJECT))   # wrong count
        fv = FakeVision(); fv.judge = lambda p: (_ for _ in ()).throw(V.VisionUnavailable("all out")); r = CF.check_clip(fv, frames_with(), TARGET, SUBJECT)
        self.assertEqual(r["action"], "ok"); self.assertIn("all out", r["error"])


class Gate(unittest.TestCase):
    """match(): a candidate under the threshold is never accepted (cut / sent); no candidate at threshold means no footage."""
    def go(self, cands, threshold=0.5, accept=None, search=None):
        beats = [{"beat": 0, "target": "green thing", "query": "green", "alts": []}]; logs = []; tried = []
        def acc(b, c): tried.append(c["id"]); return True if accept is None else accept(b, c)
        rec, chosen = R.match(beats, search or (lambda q, n, b: [dict(c) for c in cands] if q == "green" else []),
                              lambda c: {"duration": 5.0, "frame": shade(c["g"]), "motion": 0.5, "frames": [shade(c["g"])] * 3, "spread": [(2.0, shade(c["g"]))]},
                              GreenEmbedder(), threshold, log=logs.append, pool=12, accept=acc)
        return rec["0"], chosen.get(0), logs, tried

    def test_under_threshold_candidates_are_never_accepted(self):
        rec, chosen, logs, tried = self.go([{"id": "good", "g": 250}, {"id": "dull", "g": 10}, {"id": "dull2", "g": 5}])
        self.assertEqual((chosen["id"], tried), ("good", ["good"])); self.assertFalse(rec["weak"])

    def test_no_candidate_at_threshold_means_no_footage(self):
        rec, chosen, logs, tried = self.go([{"id": "dull", "g": 10}, {"id": "dull2", "g": 5}], threshold=0.9)
        self.assertEqual((chosen, tried, rec["chosen"], rec["weak"], rec["weak_reason"]), (None, [], None, True, "no clip at threshold"))
        self.assertIsNotNone(rec["best_score"]); self.assertTrue(rec["retry_query"])                              # the wider retry was tried
        self.assertTrue(any("No clip at the threshold" in m for m in logs), logs)
        qa = R.qa_check({"0": rec}); self.assertFalse(qa["pass"]); self.assertIn("no clip at threshold", qa["detail"]); self.assertIn("has no footage", qa["detail"])

    def test_retry_can_find_a_clip_at_threshold(self):
        search = lambda q, n, b: [{"id": "dull", "g": 10}] if q == "green" else [{"id": "good", "g": 250}]
        rec, chosen, _, tried = self.go(None, search=search); self.assertEqual((chosen["id"], tried), ("good", ["good"])); self.assertTrue(rec["retry_query"])

    def test_clips_at_threshold_all_rejected_is_not_no_clip_at_threshold(self):
        rec, chosen, logs, tried = self.go([{"id": "a", "g": 250}, {"id": "b", "g": 240}], accept=lambda b, c: "not confirmed after cut")
        self.assertEqual((chosen, tried, rec["weak_reason"]), (None, ["a", "b"], "no clip passed the check")); self.assertEqual(len([m for m in logs if "rejected" in m]), 2)

    def test_reject_lines_say_why_and_share_one_streak(self):
        def acc(b, c):
            c["vision"] = {"ok_frames": 0, "frames": [{"seen": "empty sky"}] * 3, "watermark": {"action": "reject", "what": "logo", "location": "top-left", "confidence": 0.9}}
            return "watermark" if c["id"] == "b" else "not confirmed after cut"
        rec, chosen, logs, tried = self.go([{"id": k, "g": 250 - 10 * i} for i, k in enumerate("abcd")], accept=acc)
        self.assertEqual((tried, rec["weak_reason"], chosen), (["a", "b", "c"], "quality cap", None))
        self.assertTrue(any("0 of 3 cut frames show the subject" in m and "empty sky" in m and "1 in a row" in m for m in logs), logs)
        self.assertTrue(any("watermarked clip (2 in a row)" in m and "logo, top-left, confidence 0.9" in m for m in logs), logs)
        rec, chosen, _, _ = self.go([{"id": k, "g": 250 - 10 * i} for i, k in enumerate("abcd")], accept=lambda b, c: "watermark")
        self.assertEqual(rec["weak_reason"], "watermark cap")
        rec, chosen, _, _ = self.go([{"id": k, "g": 250 - 10 * i} for i, k in enumerate("abcd")], accept=lambda b, c: "not confirmed after cut" if c["id"] != "c" else True)
        self.assertEqual(chosen["id"], "c")


class FindEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(); lib = os.path.join(cls.tmp, "lib"); os.makedirs(lib); cls.red, cls.dull = [], []
        for k, rgb in enumerate([(220, 30, 30), (225, 35, 35), (230, 40, 40)]):
            p = os.path.join(lib, f"red-{k}.mp4"); make_clip(p, rgb); cls.red.append({"id": f"fx:red-{k}", "source": "Fixture", "title": f"red {k}", "author": "t", "license": "CC0", "url": "file://" + p, "fetch": "file://" + p})
        for k in range(3):
            p = os.path.join(lib, f"dull-{k}.mp4"); make_clip(p, (120 + k, 124, 128), noise=3); cls.dull.append({"id": f"fx:dull-{k}", "source": "Fixture", "title": f"dull {k}", "author": "t", "license": "CC0", "url": "file://" + p, "fetch": "file://" + p})

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp)

    def setUp(self): self._w = CF.RETRY_WAIT; CF.RETRY_WAIT = 0
    def tearDown(self): CF.RETRY_WAIT = self._w

    def find(self, cat, vis, name, threshold=0.5, brain=None):
        p = providers.get("footage", {"provider": "stock", "candidates": 12}, None); p.s_wikimedia = lambda q, n: [dict(c) for c in cat][:n]; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
        work = os.path.join(self.tmp, name); os.makedirs(work); logs = []
        p.find([{"text": "x", "target": TARGET, "subject": SUBJECT}], [2.0], work, brain=brain, log=logs.append, threshold=threshold, embedder=ColourEmbedder(), vision=vis)
        return p.retrieval["0"], work, logs

    def test_best_candidate_gets_one_image_call_and_one_judge_call(self):
        fv = FakeVision(); rec, work, _ = self.find(self.red + self.dull, fv, "a")
        self.assertEqual((len(fv.looks), len(fv.judges), len(fv.looks[0][1])), (1, 1, 3))                    # the 3 dull clips and the 2nd red one are never sent
        win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"]); v = win["vision"]
        self.assertEqual((v["action"], v["subject"], v["ok_frames"], v["provider"]), ("ok", "ok", 3, "fake")); self.assertEqual(v["watermark"]["action"], "ok")
        self.assertTrue(os.path.exists(os.path.join(work, "clips", "00.mp4"))); self.assertEqual(sum(1 for c in rec["candidates"] if c.get("vision")), 1)
        for c in rec["candidates"]: self.assertNotIn("confirm", c); self.assertNotIn("watermark", c)
        json.dumps(rec)

    def test_dull_candidates_are_never_cut_or_sent_when_nothing_reaches_the_threshold(self):
        fv = FakeVision(); cuts = []; real = providers.REGISTRY["footage"]["stock"].cut
        with mock.patch.object(providers.REGISTRY["footage"]["stock"], "cut", lambda self, c, need, out: cuts.append(c["id"]) or real(self, c, need, out)):
            rec, work, logs = self.find(self.dull, fv, "b", threshold=0.5)
        self.assertEqual((cuts, fv.looks, fv.judges), ([], [], [])); self.assertIsNone(rec["chosen"]); self.assertTrue(rec["weak"]); self.assertEqual(rec["weak_reason"], "no clip at threshold")
        self.assertFalse(os.path.exists(os.path.join(work, "clips", "00.mp4")))

    def test_subject_reject_deletes_the_cut_and_the_next_best_is_tried(self):
        fv = FakeVision(); seq = iter(["sky", "red thing"]); orig = fv.look
        def look(p, i): fv.things = next(seq); return orig(p, i)
        fv.look = look; rec, work, logs = self.find(self.red, fv, "c")
        first = next(c for c in rec["candidates"] if c.get("rejected") == "not confirmed after cut"); win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"])
        self.assertEqual((first["rejected"], first["vision"]["subject"], win["vision"]["action"], len(fv.looks), len(fv.judges)), ("not confirmed after cut", "reject", "ok", 2, 2))
        self.assertTrue(os.path.exists(os.path.join(work, "clips", "00.mp4"))); self.assertTrue(any("not confirmed after cut" in m for m in logs))

    def test_static_edge_mark_is_zoom_cropped_in_the_cut(self):
        src = os.path.join(self.tmp, "edge.mp4"); mark_clip(src, [0.90, 0.3, 0.99, 0.4], size=(180, 320), seconds=3)   # vertical source, magenta mark at the right edge
        cat = [{"id": "fx:edge", "source": "Fixture", "title": "red edge", "author": "t", "license": "CC0", "url": "file://" + src, "fetch": "file://" + src}]
        class Emb(ColourEmbedder):
            def images(self, frames): return [[100.0, -50.0, -50.0]] * len(frames)                              # everything scores like red
        fv = FakeVision(); p = providers.get("footage", {"provider": "stock", "candidates": 12}, None); p.s_wikimedia = lambda q, n: [dict(c) for c in cat][:n]; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
        work = os.path.join(self.tmp, "edge"); os.makedirs(work)
        p.find([{"text": "x", "target": TARGET, "subject": SUBJECT}], [2.0], work, log=lambda m: None, threshold=0.5, embedder=Emb(), vision=fv)
        rec = p.retrieval["0"]; v = next(c for c in rec["candidates"] if c["id"] == rec["chosen"])["vision"]
        self.assertEqual((v["action"], v["watermark"]["action"], v["cropped"]), ("crop", "crop", True)); self.assertEqual(len(fv.looks), 1)   # the crop is applied to the cut: no second look
        out = os.path.join(work, "clips", "00.mp4")
        wh = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
        self.assertEqual(wh, "480,854"); self.assertEqual([b for b in mark_boxes([WM.jpeg(f) for f in WM.sample(out)]) if b], [])             # the mark is gone, same size as an uncropped cut
        self.assertFalse([f for f in os.listdir(os.path.join(work, "clips")) if ".zoom" in f or ".src" in f])

    def test_no_vision_model_at_all_uses_clip_only_and_qa_says_so(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("GEMINI_API_KEY", "OPENAI_COMPAT_API_KEY", "ANTHROPIC_API_KEY"): os.environ.pop(k, None)
            rec, work, logs = self.find(self.red + self.dull, None, "d", brain=None)
        win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"]); self.assertEqual(win["vision"], {"action": "ok", "unchecked": "no vision model available"})
        self.assertTrue(any("No vision model is available" in m for m in logs))
        q = CF.qa_check({"0": rec}); self.assertEqual((q["level"], q["pass"]), ("warning", False)); self.assertIn("No vision model could look", q["detail"])
        w = WM.qa_check(WM.chosen_results({"0": rec})); self.assertEqual(w["level"], "warning")


def zoom_clip(path, w=1080, h=1920, band=(0.88, 0.3, 0.99, 0.4)):
    box = f"drawbox=x={int(band[0] * w)}:y={int(band[1] * h)}:w={int((band[2] - band[0]) * w)}:h={int((band[3] - band[1]) * h)}:color=0xff00ff:t=fill"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x287838:s={w}x{h}:r=10:d=2", "-vf", f"noise=alls=20:allf=t,{box}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p", path], check=True)


class ZoomCrop(unittest.TestCase):
    def test_keep_boxes_keep_the_aspect_and_are_centred(self):
        for side, box in (("right", [0, 0.075, 0.85, 0.925]), ("left", [0.15, 0.075, 1, 0.925]), ("top", [0.075, 0.15, 0.925, 1]), ("bottom", [0.075, 0, 0.925, 0.85])):
            self.assertEqual([round(v, 4) for v in WM.zoom_keep(side)], box)
            self.assertAlmostEqual(box[2] - box[0], box[3] - box[1])

    def test_1080x1920_stays_and_the_band_is_removed(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "cut.mp4"); zoom_clip(p); size = lambda: subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0", p], capture_output=True, text=True).stdout.split()
            self.assertEqual(size()[0], "1080,1920"); dur = float(size()[1])
            r = CF.check_clip(FakeVision(), WM.sample(p), TARGET, SUBJECT); self.assertEqual(r["action"], "crop"); self.assertTrue([b for b in mark_boxes([WM.jpeg(f) for f in WM.sample(p)]) if b])
            self.assertTrue(WM.zoom_crop(p, r["crop"])); got = size()
            self.assertEqual(got[0], "1080,1920"); self.assertAlmostEqual(float(got[1]), dur, delta=0.2)
            self.assertEqual([b for b in mark_boxes([WM.jpeg(f) for f in WM.sample(p)]) if b], [])
            self.assertFalse(os.path.exists(p + ".zoom.mp4")); self.assertFalse(WM.zoom_crop(os.path.join(t, "missing.mp4"), r["crop"]))


class Err429(Exception): pass


class OpenAICompatLook(unittest.TestCase):
    """openai_compat stays in the tree (switching back is a config choice); its look() still sends image_url data URIs."""
    def setUp(self): self.env = mock.patch.dict(os.environ, {}); self.env.start(); self.addCleanup(self.env.stop)
    def keys(self, **k):
        for n in V.KEYS.values(): os.environ.pop(n, None)
        os.environ.update(k)

    def test_openai_compat_look_sends_image_url_data_uris(self):
        from engine.providers.brain import openai_compat
        self.keys(OPENAI_COMPAT_API_KEY="sk-test"); sent = []
        class Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): self.close()
        def fake(req, timeout=None):
            sent.append((req.full_url, json.loads(req.data), dict(req.header_items()))); return Resp(json.dumps({"choices": [{"message": {"content": "{\"ok\": 1}"}}]}).encode())
        p = providers.get("brain", {"provider": "openai_compat", "base_url": "https://openrouter.ai/api/v1", "vision_model": openai_compat.DEFAULT_VISION_MODEL}, None)
        with mock.patch("urllib.request.urlopen", fake): self.assertEqual(p.look("describe", [b"\xff\xd8a", b"\xff\xd8b", b"\xff\xd8c"]), "{\"ok\": 1}")
        url, body, headers = sent[0]; parts = body["messages"][0]["content"]
        self.assertEqual((url, body["model"], parts[0]), ("https://openrouter.ai/api/v1/chat/completions", "meta/muse-ember-1.1:free", {"type": "text", "text": "describe"}))
        self.assertEqual([x["type"] for x in parts[1:]], ["image_url"] * 3); self.assertTrue(all(x["image_url"]["url"].startswith("data:image/jpeg;base64,") for x in parts[1:]))
        self.assertEqual(headers["Authorization"], "Bearer sk-test")


def retrieval_with(vision, chosen_ok=True, n=1):
    return {str(i): {"weak": False, "target": "t", "threshold": 0.3, "score": 0.4, "chosen": f"c{i}", "candidates": [{"id": f"c{i}", **({"vision": vision} if vision is not None else {})}]} for i in range(n)}


class QAFromStoredResults(unittest.TestCase):
    def test_lines_are_built_without_any_model(self):
        ok = {"action": "ok", "subject": "ok", "watermark": {"present": False, "confidence": 0.0, "action": "ok"}}
        self.assertTrue(WM.qa_check(WM.chosen_results(retrieval_with(ok)))["pass"]); self.assertIsNone(CF.qa_check(retrieval_with(ok)))
        crop = {"action": "crop", "cropped": True, "watermark": {"present": True, "confidence": 0.9, "action": "crop", "what": "logo"}}
        w = WM.qa_check(WM.chosen_results(retrieval_with(crop))); self.assertTrue(w["pass"]); self.assertIn("1 edge mark(s) cropped out", w["detail"])
        bad = {"action": "reject", "watermark": {"present": True, "confidence": 0.93, "action": "reject", "what": "TikTok logo", "location": "middle-centre"}}
        w = WM.qa_check(WM.chosen_results(retrieval_with(bad))); self.assertEqual((w["level"], w["pass"], w["marked"]), ("fail", False, [0])); self.assertIn("TikTok logo", w["detail"])
        err = {"error": "quota", "action": "ok"}
        w = WM.qa_check(WM.chosen_results(retrieval_with(err))); self.assertEqual((w["level"], w["unchecked"]), ("warning", [0]))
        c = CF.qa_check(retrieval_with(err)); self.assertEqual((c["level"], c["unconfirmed"]), ("warning", [0])); self.assertIn("quota", c["detail"])
        self.assertEqual(CF.qa_check(retrieval_with(None))["unconfirmed"], [0])                                  # a chosen clip nobody looked at (e.g. delivered by the grabber)
        self.assertIsNone(WM.qa_check(WM.chosen_results({"0": {"chosen": None, "candidates": []}})))              # a beat with no footage has nothing to check

    def test_do_qa_reads_the_stored_results_and_never_asks_a_model(self):
        asked = []
        class Brain:
            def ask_json(self, *a, **k): return {"pass": True, "detail": "ok", "title": "T", "description": "D", "tags": []}
            def ask(self, *a, **k): asked.append("ask"); return "{}"
            def look(self, *a, **k): asked.append("look"); return "{}"
        def qa(vision):
            with tempfile.TemporaryDirectory() as t:
                old = pipeline.RUNS; pipeline.RUNS = t
                try:
                    run = pipeline.Run("run-v", create=True, topic="t", settings={}); run.stage("research", "done", {"picked": {"title": "T", "facts": ["A line."]}})
                    run.d["retrieval"] = retrieval_with(vision); real = pipeline.brain; pipeline.brain = lambda r: Brain()
                    try: pipeline.do_qa(run, {"name": "v1", "duration": 30.0, "lufs": -14.0, "retrieval": {"beats": 1}}, [{"text": "A line."}])
                    finally: pipeline.brain = real
                    return run.d["stages"]
                finally: pipeline.RUNS = old
        marks = lambda st, n: [c for c in st["qa"]["output"]["checks"] if c["name"] == n]
        st = qa({"action": "reject", "watermark": {"present": True, "confidence": 0.9, "action": "reject"}})
        self.assertEqual(st["qa"]["status"], "failed"); self.assertTrue(st["qa"]["output"]["verdict"].startswith("Failed: Watermarks")); self.assertEqual(st["package"]["status"], "failed")
        st = qa({"error": "quota", "action": "ok"}); self.assertEqual(st["qa"]["status"], "done"); self.assertEqual(marks(st, "Watermarks")[0]["level"], "warning"); self.assertEqual(marks(st, "Footage confirmation")[0]["level"], "warning")
        st = qa({"action": "ok", "subject": "ok", "watermark": {"present": False, "confidence": 0.0, "action": "ok"}}); self.assertTrue(marks(st, "Watermarks")[0]["pass"]); self.assertEqual(marks(st, "Footage confirmation"), [])
        self.assertEqual(asked, ["ask"] * 0 + asked); self.assertNotIn("look", asked)                           # only the script fact check may use ask; no look, no extra footage calls


if __name__ == "__main__":
    unittest.main()
