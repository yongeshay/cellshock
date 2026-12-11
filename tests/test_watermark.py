"""Watermark check: the decision rule, the crop, the candidate loop, the scan of cut clips and the QA hard fail.
The vision model is a stand-in here (it "sees" a pure-magenta patch as a watermark and reports its box). The real model is run
on the real watermarked frames by `python -m engine.pipeline watermarks` (result in runs/_watermark.json), checked below."""
import io, json, os, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image, ImageDraw            # noqa: E402
from engine import retrieval as R, watermark as WM, providers, pipeline  # noqa: E402

MAGENTA = (255, 0, 255)


def fake_look(prompt, images):
    """Stand-in vision model: finds pure-magenta pixels in each JPEG and answers in the JSON the real model is asked for."""
    boxes = []
    for b in images:
        im = Image.open(io.BytesIO(b)).convert("RGB"); w, h = im.size; px = im.load()
        hit = [(x, y) for y in range(0, h, 2) for x in range(0, w, 2) if px[x, y][0] > 200 and px[x, y][1] < 90 and px[x, y][2] > 200]
        xs, ys = [p[0] for p in hit], [p[1] for p in hit]
        boxes.append([min(xs) / w, min(ys) / h, (max(xs) + 2) / w, (max(ys) + 2) / h] if hit else None)
    found = any(boxes)
    return json.dumps({"present": found, "confidence": 0.95 if found else 0.03, "boxes": boxes, "what": "magenta mark" if found else ""})


def frame(mark=None, size=(320, 180), colour=(40, 120, 60)):
    im = Image.new("RGB", size, colour)
    if mark: ImageDraw.Draw(im).rectangle([int(mark[0] * size[0]), int(mark[1] * size[1]), int(mark[2] * size[0]) - 1, int(mark[3] * size[1]) - 1], fill=MAGENTA)
    return im


def clip(path, mark=None, size=(320, 180), colour="0x287838", seconds=3):
    vf = "noise=alls=20:allf=t"
    if mark: vf += f",drawbox=x={int(mark[0] * size[0])}:y={int(mark[1] * size[1])}:w={int((mark[2] - mark[0]) * size[0])}:h={int((mark[3] - mark[1]) * size[1])}:color=0xff00ff:t=fill"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={colour}:s={size[0]}x{size[1]}:r=15:d={seconds}", "-vf", vf,
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv444p", path], check=True)


def seen(box, conf=0.9, n=3, moved=None):
    """A parsed answer: the mark at `box` in n frames; `moved` puts it elsewhere in the last frame."""
    return WM.parse({"present": True, "confidence": conf, "boxes": [box] * (n - 1) + [moved or box]}, n)


class Rule(unittest.TestCase):
    def test_parse(self):
        r = WM.parse('noise {"present": true, "confidence": 0.9, "boxes": [[0.8, 0.86, 0.98, 0.97], [0.81, 0.86, 0.98, 0.97], [0.8, 0.87, 0.97, 0.97]], "what": "TikTok logo"} noise')
        self.assertTrue(r["present"]); self.assertEqual(r["confidence"], 0.9); self.assertEqual(r["location"], "bottom-right"); self.assertTrue(r["static"])
        self.assertEqual(r["box"], [0.8, 0.86, 0.98, 0.97])                                               # union of the three
        gone = WM.parse({"present": False, "confidence": 0.9, "boxes": [[0, 0, 1, 1]]})
        self.assertEqual((gone["confidence"], gone["box"], gone["static"]), (0.0, None, False))
        self.assertIsNone(WM.parse({"present": True, "confidence": 1, "boxes": [[0.5, 0.5, 0.4, 0.6]] * 3})["box"])   # not a box
        self.assertRaises(Exception, WM.parse, "no json here")

    def test_static_means_all_three_frames_same_place(self):
        b = [0.86, 0.4, 0.99, 0.6]
        self.assertTrue(seen(b)["static"])
        self.assertFalse(seen(b, moved=[0.02, 0.02, 0.14, 0.1])["static"])                               # jumps to another corner
        self.assertFalse(WM.parse({"present": True, "confidence": 0.9, "boxes": [b, b, None]})["static"])  # missing in one frame
        self.assertFalse(WM.parse({"present": True, "confidence": 0.9, "boxes": [b, b]}, 2)["static"])    # only 2 frames to go on
        self.assertTrue(seen(b, moved=[0.87, 0.41, 0.99, 0.61])["static"])                               # model jitter under 4% is still static

    def test_confidence_must_be_above_0_7(self):
        self.assertEqual(WM.decide(seen([0.3, 0.3, 0.6, 0.6], 0.7))["action"], "ok")
        self.assertEqual(WM.decide(seen([0.3, 0.3, 0.6, 0.6], 0.71))["action"], "reject")
        self.assertEqual(WM.decide({"present": False, "confidence": 0.0, "box": None})["action"], "ok")

    def test_reject_by_default_crop_only_when_static_and_inside_the_outer_15_percent(self):
        d = lambda box, size=(1920, 1080), **kw: WM.decide(seen(box, **kw), size)
        self.assertEqual(d([0.86, 0.4, 0.99, 0.6]), {"action": "crop", "crop": [0, 0, 0.85, 1], "side": "right"})
        self.assertEqual(d([0.3, 0.0, 0.7, 0.15])["side"], "top"); self.assertEqual(d([0.0, 0.2, 0.15, 0.4])["side"], "left")
        self.assertEqual(d([0.3, 0.86, 0.7, 1.0])["crop"], [0, 0, 1, 0.85])
        self.assertEqual(d([0.80, 0.4, 0.99, 0.6])["action"], "reject")                                  # reaches past the 15% band
        self.assertEqual(d([0.4, 0.4, 0.6, 0.6])["action"], "reject")                                    # middle of the picture
        self.assertEqual(d([0.86, 0.87, 0.99, 0.98], moved=[0.01, 0.02, 0.14, 0.12])["action"], "reject")  # in the margin, but it moves
        self.assertEqual(d([0.86, 0.4, 0.99, 0.6], n=2)["action"], "reject")                             # in the margin, but not seen in 3 frames
        self.assertEqual(WM.decide({"present": True, "confidence": 0.9, "box": None})["action"], "reject")  # sure of a mark, no place given

    def test_corner_mark_cuts_the_side_that_costs_least(self):
        self.assertEqual(WM.decide(seen([0.86, 0.87, 0.99, 0.98]), (1920, 1080))["side"], "right")       # wide source: width is spare
        self.assertEqual(WM.decide(seen([0.86, 0.87, 0.99, 0.98]), (1080, 2400))["side"], "bottom")      # tall source: height is spare

    def test_crop_filter_is_even_and_inside(self):
        self.assertEqual(WM.crop_filter([0, 0, 0.85, 1], 1920, 1080), "crop=1632:1080:0:0")
        self.assertEqual(WM.crop_filter([0, 0.15, 1, 1], 853, 481), "crop=852:408:0:72")

    def test_detect_reports_an_error_instead_of_guessing(self):
        def broken(prompt, images): raise SystemExit("Gemini API error 429")
        r = WM.inspect(broken, [frame()])
        self.assertIn("429", r["error"]); self.assertEqual(r["action"], "ok"); self.assertNotIn("present", r)
        self.assertEqual(WM.detect(fake_look, []), {"error": "no frames"})

    def test_three_frames_are_sent(self):
        sent = []
        WM.detect(lambda p, ims: sent.append((p, ims)) or '{"present": false, "confidence": 0}', [frame()] * 5)
        self.assertEqual(len(sent[0][1]), 3); self.assertIn("3 frames", sent[0][0])


class CutAndQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); t = cls.tmp.name; os.makedirs(f"{t}/clips")
        clip(f"{t}/edge.mp4", [0.87, 0.05, 0.99, 0.2]); clip(f"{t}/middle.mp4", [0.4, 0.4, 0.6, 0.6]); clip(f"{t}/clean.mp4")
        cls.p = providers.get("footage", {"provider": "stock"}, None)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def cut(self, name, out):
        t = self.tmp.name; frames = WM.sample(f"{t}/{name}.mp4")
        c = {"id": name, "source": "Fixture", "fetch": "file://" + f"{t}/{name}.mp4", "duration": 3.0, "watermark": WM.inspect(fake_look, frames)}
        self.assertTrue(self.p.cut(c, 2.0, f"{t}/clips/{out}.mp4")); return c

    def test_sample_gives_three_frames(self):
        self.assertEqual(len(WM.sample(f"{self.tmp.name}/clean.mp4")), 3)

    def test_cut_no_longer_crops_the_source(self):
        c = self.cut("edge", "00"); self.assertEqual(c["watermark"]["action"], "crop")      # a stale source-frame verdict on the candidate is ignored by cut(): the zoom-crop is applied to the CUT in find()
        self.assertFalse([f for f in os.listdir(f"{self.tmp.name}/clips") if ".src" in f])      # temp files cleaned up

    def test_qa_hard_fail_and_unchecked(self):
        t = self.tmp.name; self.cut("clean", "01")
        c = {"id": "m", "source": "Fixture", "fetch": "file://" + f"{t}/middle.mp4", "duration": 3.0}      # a marked clip that slipped through uninspected
        self.assertTrue(self.p.cut(c, 2.0, f"{t}/clips/02.mp4"))
        out = {"1": WM.detect(fake_look, WM.sample(f"{t}/clips/01.mp4")), "2": WM.detect(fake_look, WM.sample(f"{t}/clips/02.mp4"))}
        self.assertFalse(out["1"]["present"]); self.assertTrue(out["2"]["present"])
        qa = WM.qa_check(out)
        self.assertFalse(qa["pass"]); self.assertEqual(qa["level"], "fail"); self.assertEqual(qa["marked"], [2]); self.assertIn("beat 3", qa["detail"])
        ok = WM.qa_check({"1": out["1"]}); self.assertTrue(ok["pass"])
        unchecked = WM.qa_check({"1": {"error": "this brain has no vision model"}})
        self.assertFalse(unchecked["pass"]); self.assertEqual(unchecked["level"], "warning"); self.assertIn("Could not check", unchecked["detail"])
        self.assertIsNone(WM.qa_check({}))


class QAVerdict(unittest.TestCase):
    """do_qa: a watermark is a hard fail (stage failed, no upload package); a weak footage match alone is only a warning."""
    def qa(self, watermark_verdict):
        with tempfile.TemporaryDirectory() as t:
            old = pipeline.RUNS; pipeline.RUNS = t
            try:
                run = pipeline.Run("run-wm", create=True, topic="t", settings={})
                run.stage("research", "done", {"picked": {"title": "T", "facts": ["A line."]}})
                run.d["retrieval"] = {"0": {"weak": False, "target": "t", "threshold": 0.3, "score": 0.4, "chosen": "a", "candidates": [{"id": "a", "vision": {"action": watermark_verdict.get("action"), "watermark": watermark_verdict}}]}}   # the stored result of the chosen clip
                v = {"name": "v1", "duration": 30.0, "lufs": -14.0, "retrieval": {"beats": 1}}
                class Brain:
                    def ask_json(self, *a, **k): return {"pass": True, "detail": "ok", "title": "T", "description": "D", "tags": []}
                    def ask(self, *a, **k): return "{}"
                real = pipeline.brain; pipeline.brain = lambda run: Brain()
                try: pipeline.do_qa(run, v, [{"text": "A line."}])
                finally: pipeline.brain = real
                return run.d["stages"]
            finally: pipeline.RUNS = old

    def test_watermark_is_a_hard_fail(self):
        st = self.qa({"present": True, "confidence": 0.93, "box": [0.4, 0.4, 0.6, 0.6], "location": "middle-centre", "what": "TikTok logo", "action": "reject"})
        self.assertEqual(st["qa"]["status"], "failed"); self.assertTrue(st["qa"]["output"]["verdict"].startswith("Failed: Watermarks"))
        self.assertEqual(st["package"]["status"], "failed"); self.assertNotIn("output", st["package"])
        wm = [c for c in st["qa"]["output"]["checks"] if c["name"] == "Watermarks"][0]; self.assertEqual(wm["level"], "fail"); self.assertFalse(wm["pass"])

    def test_clean_clips_pass(self):
        st = self.qa({"present": False, "confidence": 0.0, "box": None, "location": None, "what": "", "action": "ok"})
        self.assertEqual(st["qa"]["status"], "done"); self.assertTrue([c for c in st["qa"]["output"]["checks"] if c["name"] == "Watermarks"][0]["pass"])
        self.assertNotEqual(st["package"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
