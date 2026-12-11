"""The `accuracy` stage (production vision check on the frozen pair set) and the `sources` stage (what Pexels / Pixabay return). Stand-in vision, no network.
These tests never read runs/_accuracy.json or runs/_sources.json: those are written by the live stages."""
import io, json, os, re, shutil, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402
from engine import accuracy, confirm as CF, pipeline, providers  # noqa: E402


class StandIn:
    """Frames are flat colours: red shows an apple, blue shows a boat, black makes the call fail. The judge says the subject is visible when it is listed."""
    def __init__(self): self.looks, self.judges = [], []; self.last = {"look": "stand-in", "judge": "stand-in"}
    def available(self): return True
    def look(self, prompt, images):
        self.looks.append(len(images)); out = []
        for b in images:
            px = Image.open(io.BytesIO(b)).convert("RGB").resize((1, 1)).getpixel((0, 0))
            if px[0] < 30 and px[2] < 30: raise RuntimeError("model unavailable")
            out.append({"things": ["apple" if px[0] > px[2] else "boat"], "seen": "a thing", "watermark": None})
        return json.dumps({"frames": out, "watermark_present": False, "watermark_confidence": 0.0, "watermark_what": ""})
    def judge(self, prompt):
        self.judges.append(prompt); described, _, rest = prompt.partition("The shot should show")
        ok = re.search(r'\("([^"]+)"\)', rest).group(1) in described               # the subject named in the question is among the described things
        return json.dumps({"frames": [{"subject_visible": "clearly" if ok else "no", "score": 0.9 if ok else 0.1}] * 3})


PAIRS = [("p1", "good", "apple on a table", (220, 30, 30), "lab"), ("p2", "bad", "apple on a table", (30, 30, 220), "lab"),     # right, right
         ("p3", "good", "apple on a table", (30, 30, 220), "sport"),                                                       # wrong: the frame shows a blue thing
         ("p4", "bad", "boat on a lake", (0, 0, 0), "sport")]                                                           # the vision call fails: wrong


class Accuracy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.tmp); os.makedirs(f"{self.tmp}/frames")
        for pid, _, _, rgb, _ in PAIRS: Image.new("RGB", (64, 64), rgb).save(f"{self.tmp}/frames/{pid}.jpg")
        json.dump({"about": "x", "pairs": [{"id": pid, "frame": f"frames/{pid}.jpg", "target": target, "subject": target.split()[0], "niche": niche, "expected": exp}
                                          for pid, exp, target, _, niche in PAIRS]}, open(f"{self.tmp}/pairs.json", "w"))
        w = mock.patch.object(CF, "RETRY_WAIT", 0); w.start(); self.addCleanup(w.stop)

    def test_accuracy_counts_errors_as_wrong(self):
        vis = StandIn(); out = accuracy.run(vis, self.tmp)
        self.assertEqual((out["pairs"], out["correct"], out["accuracy"], out["errors"]), (4, 2, 0.5, 1))
        self.assertEqual(out["by_expected"], {"good": {"n": 2, "correct": 1}, "bad": {"n": 2, "correct": 1}})
        self.assertEqual(out["by_niche"], {"lab": {"n": 2, "correct": 2}, "sport": {"n": 2, "correct": 0}}); self.assertEqual(out["providers"], {"stand-in": 3})
        rows = {r["id"]: r for r in out["rows"]}; self.assertEqual([r["id"] for r in out["rows"]], ["p1", "p2", "p3", "p4"])   # in the set's order whatever the threads did
        self.assertEqual((rows["p1"]["predicted"], rows["p1"]["subject"], rows["p1"]["ok_frames"], rows["p1"]["things"], rows["p1"]["target"]), ("good", "ok", 3, ["apple"], "apple on a table"))
        self.assertEqual((rows["p2"]["predicted"], rows["p2"]["subject"], rows["p2"]["ok_frames"]), ("bad", "reject", 0)); self.assertEqual(rows["p3"]["predicted"], "bad")
        self.assertEqual((rows["p4"]["predicted"], "model unavailable" in rows["p4"]["error"]), (None, True)); self.assertEqual(set(rows["p1"]), {"id", "niche", "expected", "predicted", "subject", "target", "things", "ok_frames", "provider"})
        json.dumps(out); self.assertTrue(out["t"])

    def test_each_pair_is_one_image_call_with_the_frame_three_times_and_one_judge_call(self):
        vis = StandIn(); accuracy.check_pair(vis, json.load(open(f"{self.tmp}/pairs.json"))["pairs"][0], self.tmp)
        self.assertEqual((vis.looks, len(vis.judges)), ([3], 1))

    def test_summary_line_and_empty_set(self):
        out = accuracy.run(StandIn(), self.tmp); line = accuracy.line(out)
        self.assertIn("2/4", line); self.assertIn("50.0%", line); self.assertIn("errors 1", line); self.assertNotIn("\n", line)
        self.assertEqual(accuracy.summarize([])["accuracy"], 0.0)

    def test_the_frozen_set_is_complete_and_b19_is_a_horse(self):
        d = json.load(open(os.path.join(accuracy.SET, "pairs.json"))); pairs = d["pairs"]
        self.assertEqual((len(pairs), sum(p["expected"] == "good" for p in pairs)), (40, 20)); self.assertTrue(all(os.path.exists(os.path.join(accuracy.SET, p["frame"])) for p in pairs))
        b19 = next(p for p in pairs if p["id"] == "b19")
        self.assertEqual((b19["target"], b19["subject"], b19["expected"]), ("horse galloping along the beach", "horse", "bad")); self.assertIn("horse", b19["why"])

    def test_stage_is_wired_without_a_run_id(self):
        self.assertIn("accuracy", pipeline.STAGES); self.assertIn("sources", pipeline.STAGES)
        for stage in ("accuracy", "sources"):
            called = []
            with mock.patch.object(pipeline, f"do_{stage}", lambda *a: called.append(stage)), mock.patch.object(sys, "argv", ["pipeline", stage]): pipeline.main()
            self.assertEqual(called, [stage])


class Sources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.tmp); old = pipeline.RUNS; pipeline.RUNS = self.tmp; self.addCleanup(setattr, pipeline, "RUNS", old)
        e = mock.patch.dict(os.environ, {"PEXELS_API_KEY": "k", "PIXABAY_API_KEY": "k"}); e.start(); self.addCleanup(e.stop); providers.load_all()
        self.stock = providers.REGISTRY["footage"]["stock"]

    def clip(self, i, w, h): return {"id": f"x:{i}", "w": w, "h": h, "duration": 7.0 + i, "fetch": "u", "vertical": h > w}

    def go(self, pexels, pixabay):
        with mock.patch.object(self.stock, "s_pexels", pexels), mock.patch.object(self.stock, "s_pixabay", pixabay), \
             mock.patch.object(self.stock, "s_mixkit", lambda *a: []), mock.patch("engine.retrieval.probe", lambda *a, **k: {"frame": None, "error": "stub"}), mock.patch("builtins.print"): pipeline.do_sources()
        return json.load(open(os.path.join(self.tmp, "_sources.json")))

    def test_counts_vertical_and_samples_per_source_and_query(self):
        calls = []
        def pexels(inst, q, n): calls.append(("pexels", q, n)); return [self.clip(i, 1080, 1920) for i in range(5)] + [self.clip(9, 1920, 1080)]
        def pixabay(inst, q, n): calls.append(("pixabay", q, n)); return [self.clip(1, 1920, 1080)]
        out = self.go(pexels, pixabay)
        self.assertEqual(out["queries"], ["elephant walking", "elephant walking through dry grass", "honey bee on a flower"])
        self.assertEqual(len(calls), 6); self.assertTrue(all(n == 12 for _, _, n in calls)); self.assertEqual(sorted(out["sources"]), ["mixkit", "pexels", "pixabay"])
        r = out["sources"]["pexels"]["elephant walking"]; self.assertEqual((r["count"], r["vertical"], len(r["samples"])), (6, 5, 3))
        self.assertEqual(r["samples"][0], {"id": "x:0", "w": 1080, "h": 1920, "duration": 7.0}); self.assertEqual(out["sources"]["pixabay"]["honey bee on a flower"], {"count": 1, "vertical": 0, "samples": [{"id": "x:1", "w": 1920, "h": 1080, "duration": 8.0}]})

    def test_missing_key_and_errors_are_reported_not_raised(self):
        del os.environ["PIXABAY_API_KEY"]
        def pexels(inst, q, n): raise RuntimeError("HTTP Error 401")
        out = self.go(pexels, lambda *a: self.fail("no key: not called"))
        self.assertEqual(out["sources"]["pixabay"]["elephant walking"], {"skipped": "PIXABAY_API_KEY is not set"}); self.assertIn("401", out["sources"]["pexels"]["elephant walking"]["error"])

    def test_pexels_and_pixabay_candidates_carry_their_size(self):
        from engine.providers.footage import stock
        old = stock._json
        try:
            stock._json = lambda url, headers=None: {"videos": [{"id": 1, "duration": 9, "url": "p", "image": "t", "user": {"name": "u"}, "video_files": [{"width": 1080, "height": 1920, "link": "f"}]}]}
            self.assertEqual({k: self.stock({"provider": "stock"}, None).s_pexels("x", 1)[0][k] for k in ("w", "h")}, {"w": 1080, "h": 1920})
            stock._json = lambda url, headers=None: {"hits": [{"id": 2, "duration": 7, "tags": "t", "user": "u", "pageURL": "p", "videos": {"large": {"url": "L", "width": 1920, "height": 1080, "thumbnail": "th"}}}]}
            c = self.stock({"provider": "stock"}, None).s_pixabay("x", 1)[0]; self.assertEqual((c["w"], c["h"], c["vertical"]), (1920, 1080, False))
        finally: stock._json = old


if __name__ == "__main__":
    unittest.main()
