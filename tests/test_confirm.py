"""Vision confirmation, 4-frame scoring and target validation. The vision model is a stand-in (no network); CLIP is the colour stand-in from test_retrieval.
The real model is run on the real fixtures by `python -m engine.pipeline confirm` (runs/_confirm.json)."""
import json, os, shutil, subprocess, sys, tempfile, unittest, unittest.mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402
from engine import retrieval as R, confirm as CF, watermark as WM, providers  # noqa: E402
from tests.test_retrieval import ColourEmbedder, make_clip  # noqa: E402


class GreenEmbedder:
    """Score = how green the frame is (first pixel); the target text is the same for every beat."""
    name = "t"
    def texts(self, items): return [[1.0, 0.0]] * len(items)
    def images(self, frames): return [[f.getpixel((0, 0))[1] / 255.0, 0.3] for f in frames]


def shade(g): return Image.new("RGB", (32, 32), (10, g, 10))


class Verdict(unittest.TestCase):
    def test_parse_and_decide_at_the_line(self):
        self.assertEqual(CF.CONFIRM, 0.6)
        r = CF.parse('sure: {"score": 0.59, "seen": "clouds over trees"} ok')
        self.assertEqual(r, {"score": 0.59, "raw_score": 0.59, "subject_visible": None, "seen": "clouds over trees"}); self.assertEqual(CF.decide(r), "reject")
        self.assertEqual(CF.decide(CF.parse({"score": 0.6, "seen": "x"})), "ok")
        self.assertEqual(CF.parse({"score": 7, "seen": "x"})["score"], 1.0)
        self.assertRaises(ValueError, CF.parse, '{"seen": "no score"}'); self.assertRaises(Exception, CF.parse, "no json")

    def test_subject_visible_anchors_the_score(self):
        def p(cat, score):
            d = {"score": score, "seen": "x"}
            if cat is not _MISSING: d["subject_visible"] = cat
            return CF.parse(d)
        _MISSING = object()
        r = p("clearly", 0.5); self.assertEqual((r["score"], r["raw_score"], r["subject_visible"]), (0.8, 0.5, "clearly")); self.assertEqual(CF.decide(r), "ok")
        self.assertEqual(p("clearly", 0.95)["score"], 0.95)
        r = p("partly", 0.5); self.assertEqual((r["score"], r["raw_score"], r["subject_visible"]), (0.5, 0.5, "partly")); self.assertEqual(CF.decide(r), "reject")
        r = p("no", 0.7); self.assertEqual((r["score"], r["raw_score"], r["subject_visible"]), (0.2, 0.7, "no")); self.assertEqual(CF.decide(r), "reject")
        self.assertEqual(p("no", 0.1)["score"], 0.1)
        r = p(" Clearly ", 0.3); self.assertEqual((r["score"], r["subject_visible"]), (0.8, "clearly"))
        for bad in (_MISSING, None, "maybe", ""): r = p(bad, 0.45); self.assertEqual((r["score"], r["raw_score"], r["subject_visible"]), (0.45, 0.45, None))
        self.assertIn("subject_visible", CF.prompt("ocean waves", "waves"))

    def test_prompt_shows_one_frame_and_the_target(self):
        got = []
        res = CF.inspect(lambda prompt, imgs: got.append((prompt, imgs)) or '{"score": 0.1, "seen": "clouds"}', shade(100), "rocket lifting off")
        self.assertEqual(len(got[0][1]), 1); self.assertIn("rocket lifting off", got[0][0]); self.assertIn("clearly visible", got[0][0])
        self.assertEqual((res["action"], res["seen"]), ("reject", "clouds"))

    def test_subject_reaches_the_prompt_and_the_target_stays(self):
        got = []
        look = lambda prompt, imgs: got.append(prompt) or '{"score": 0.9, "seen": "waves"}'
        CF.inspect(look, shade(100), "ocean waves breaking on a sandy beach", "waves")
        self.assertIn('"waves"', got[0]); self.assertIn("ocean waves breaking on a sandy beach", got[0]); self.assertIn("SUBJECT", got[0])
        CF.inspect(look, shade(100), "ocean waves breaking on a sandy beach")                           # no subject: the target's main subject
        self.assertIn("ocean waves breaking on a sandy beach", got[1]); self.assertNotIn("SUBJECT", got[1]); self.assertIn("clearly visible", got[1])
        self.assertIn("0.8 to 1", got[1]); self.assertEqual(CF.CONFIRM, 0.6)

    def test_error_keeps_the_candidate(self):
        def boom(prompt, imgs): raise RuntimeError("quota")
        res = CF.inspect(boom, shade(100), "x"); self.assertIn("quota", res["error"]); self.assertEqual(res["action"], "ok")
        self.assertEqual(CF.inspect(lambda p, i: "not json", shade(1), "x")["action"], "ok"); self.assertEqual(CF.inspect(boom, None, "x")["error"], "no frame")
        self.assertEqual(CF.decide({"error": "x"}), "ok")


class TwoStep(unittest.TestCase):
    """The image step is blind (no target, no subject); a text judge compares the description with the shot."""
    TARGET = "rocket lifting off from a launch pad"; SUBJECT = "rocket"
    def setUp(self): self._w = CF.RETRY_WAIT; CF.RETRY_WAIT = 0
    def tearDown(self): CF.RETRY_WAIT = self._w

    def rig(self, desc, verdict):
        self.looks, self.judges = [], []
        def look(p, imgs): self.looks.append((p, imgs)); return json.dumps(desc)
        def judge(p): self.judges.append(p); return json.dumps(verdict)
        return look, judge

    def test_image_prompt_is_blind_and_judge_prompt_has_description_subject_target(self):
        desc = {"things": ["white smoke", "grey clouds"], "action": "drifting", "seen": "smoke and clouds"}
        look, judge = self.rig(desc, {"subject_visible": "no", "score": 0.7})
        res = CF.inspect(look, shade(100), self.TARGET, self.SUBJECT, judge)
        self.assertEqual(len(self.looks), 1); self.assertEqual(len(self.looks[0][1]), 1); lp = self.looks[0][0].lower()
        for w in ("rocket", "launch", "pad", "lifting", "target"): self.assertNotIn(w, lp)
        self.assertIn("do not guess", lp); self.assertIn("things", lp)
        jp = self.judges[0]
        for x in ("white smoke", "grey clouds", "drifting", "smoke and clouds", self.TARGET, '"rocket"'): self.assertIn(x, jp)
        self.assertEqual((res["score"], res["raw_score"], res["subject_visible"], res["seen"], res["action"]), (0.2, 0.7, "no", "smoke and clouds", "reject"))
        self.assertEqual(res["things"], ["white smoke", "grey clouds"])

    def test_anchoring_and_decision_through_two_steps(self):
        desc = {"things": ["rocket"], "action": "lifting off", "seen": "a rocket"}
        for cat, raw, want, act in (("clearly", 0.5, 0.8, "ok"), ("clearly", 0.95, 0.95, "ok"), ("partly", 0.5, 0.5, "reject"), ("partly", 0.6, 0.6, "ok"), ("no", 0.7, 0.2, "reject"), ("no", 0.1, 0.1, "reject")):
            look, judge = self.rig(desc, {"subject_visible": cat, "score": raw}); r = CF.inspect(look, shade(1), self.TARGET, self.SUBJECT, judge)
            self.assertEqual((r["score"], r["raw_score"], r["subject_visible"], r["action"]), (want, raw, cat, act), cat)
        look, judge = self.rig(desc, {"score": 0.45}); self.assertEqual(CF.inspect(look, shade(1), "x", None, judge)["score"], 0.45)

    def test_judge_prompt_without_subject_uses_the_default_focus(self):
        look, judge = self.rig({"things": ["a bird"]}, {"subject_visible": "clearly", "score": 0.9}); CF.inspect(look, shade(1), "bird on a branch", None, judge)
        self.assertIn("bird on a branch", self.judges[0]); self.assertNotIn("SUBJECT", self.judges[0]); self.assertIn("a bird", self.judges[0]); self.assertNotIn("{", self.judges[0].replace("{", "", 0).split("Reply with JSON only:")[0])

    def test_each_call_is_retried_once_then_error(self):
        n = {"look": 0, "judge": 0}
        def flaky_look(p, imgs):
            n["look"] += 1
            if n["look"] == 1: raise RuntimeError("503")
            return '{"things": ["rocket"], "seen": "a rocket"}'
        def judge(p): n["judge"] += 1; return '{"subject_visible": "clearly", "score": 0.9}' if n["judge"] == 2 else "garbage"
        r = CF.inspect(flaky_look, shade(1), self.TARGET, self.SUBJECT, judge)
        self.assertEqual((n["look"], n["judge"], r["action"], r["subject_visible"]), (2, 2, "ok", "clearly"))
        def dead(p, imgs): n["look"] += 1; raise RuntimeError("quota")
        n["look"] = 0; r = CF.inspect(dead, shade(1), "x", None, lambda p: "{}"); self.assertEqual(n["look"], 2); self.assertIn("quota", r["error"]); self.assertEqual(r["action"], "ok")
        look, _ = self.rig({"things": []}, {}); calls = []
        def bad_judge(p): calls.append(p); raise RuntimeError("judge down")
        r = CF.inspect(look, shade(1), "x", None, bad_judge); self.assertEqual(len(calls), 2); self.assertEqual(len(self.looks), 1); self.assertIn("judge down", r["error"])

    def test_retry_waits_ten_seconds_unless_disabled(self):
        CF.RETRY_WAIT = self._w; slept = []; old = CF.time.sleep; CF.time.sleep = slept.append
        def boom(p, imgs): raise RuntimeError("x")
        try:
            os.environ.pop("BRAIN_NO_RETRY", None); CF.inspect(boom, shade(1), "x", None, lambda p: "{}"); self.assertEqual(slept, [10])
            os.environ["BRAIN_NO_RETRY"] = "1"; slept.clear(); CF.inspect(boom, shade(1), "x", None, lambda p: "{}"); self.assertEqual(slept, [])
        finally: CF.time.sleep = old; os.environ.pop("BRAIN_NO_RETRY", None)

    def test_no_frame_and_no_judge_fallback(self):
        self.assertEqual(CF.inspect(lambda p, i: "", None, "x", None, lambda p: "")["error"], "no frame")
        got = []; r = CF.inspect(lambda p, imgs: got.append(p) or '{"score": 0.9, "seen": "waves"}', shade(1), "ocean waves", "waves", None)   # no judge: the old single call
        self.assertEqual(len(got), 1); self.assertIn("ocean waves", got[0]); self.assertEqual((r["action"], r["seen"]), ("ok", "waves")); self.assertNotIn("things", r)


class CutMatching(unittest.TestCase):
    """match(): accept returning a string rejects the candidate in the shared streak (the vision result is stored on the candidate as `vision`)."""
    cands = [{"id": f"c{k}", "g": 250 - 10 * k} for k in range(6)]

    def go(self, bad, cap=3, accept_val=None):
        asked = []; logs = []
        def accept(b, c):
            asked.append(c["id"])
            if c["id"] in bad: c["vision"] = {"action": "reject", "ok_frames": 0, "frames": [{"seen": "empty sky"}] * 3}; return "not confirmed after cut"
            return True if accept_val is None else accept_val
        beats = [{"beat": 0, "target": "green thing", "query": "green", "alts": []}]
        rec, chosen = R.match(beats, lambda q, n, b: [dict(c) for c in self.cands] if q == "green" else [],
                              lambda c: {"duration": 5.0, "frame": shade(c["g"]), "motion": 0.5, "frames": [shade(c["g"])] * 3, "spread": [(2.0, shade(c["g"]))]},
                              GreenEmbedder(), 0.5, log=logs.append, pool=12, accept=accept, cap=cap)
        return rec["0"], chosen.get(0), logs, asked

    def test_cut_reject_moves_to_the_next_candidate(self):
        rec, chosen, logs, asked = self.go({"c0"})
        self.assertEqual((chosen["id"], asked), ("c1", ["c0", "c1"])); by = {c["id"]: c for c in rec["candidates"]}
        self.assertEqual(by["c0"]["rejected"], "not confirmed after cut"); self.assertEqual(by["c0"]["vision"]["ok_frames"], 0); self.assertNotIn("vision", by["c1"])
        self.assertFalse(rec["weak"]); self.assertNotIn("weak_reason", rec); json.dumps(rec)
        self.assertTrue(any("c0" in m and "not confirmed after cut" in m and "0 of 3 cut frames" in m and "empty sky" in m and "1 in a row" in m for m in logs), logs)

    def test_cut_rejects_share_the_streak_and_cap(self):
        rec, chosen, logs, asked = self.go({"c0", "c1", "c2"})
        self.assertIsNone(chosen); self.assertEqual(asked, ["c0", "c1", "c2"]); self.assertEqual(rec["weak_reason"], "quality cap"); self.assertTrue(rec["weak"])
        self.assertTrue(any("3 clips rejected in a row" in m for m in logs)); self.assertIn("no footage (3 clips rejected in a row)", R.qa_check({"0": rec})["detail"])

    def test_false_keeps_download_failed_and_no_streak(self):
        asked = []
        def accept(b, c): asked.append(c["id"]); return len(asked) > 3
        beats = [{"beat": 0, "target": "green thing", "query": "green", "alts": []}]
        rec, chosen = R.match(beats, lambda q, n, b: [dict(c) for c in self.cands] if q == "green" else [],
                              lambda c: {"duration": 5.0, "frame": shade(c["g"]), "motion": 0.5, "frames": [shade(c["g"])] * 3, "spread": [(2.0, shade(c["g"]))]},
                              GreenEmbedder(), 0.5, log=lambda m: None, pool=12, accept=accept, cap=3)
        self.assertEqual(chosen[0]["id"], "c3"); self.assertEqual([c["rejected"] for c in rec["0"]["candidates"]][:3], ["download failed"] * 3); self.assertNotIn("weak_reason", rec["0"])


class Spread(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(); cls.late = os.path.join(cls.tmp, "late.mp4"); cls.short = os.path.join(cls.tmp, "short.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x808080:s=160x284:r=15:d=5", "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=red:t=fill:enable='gte(t,3.6)'",
                        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", cls.late], check=True)   # grey until 3.6 s, then red: the middle (2.5 s) is grey
        make_clip(cls.short, (220, 30, 30), seconds=1.5)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp)

    def test_probe_reads_four_spread_frames(self):
        p = R.probe(self.late)
        self.assertEqual([t for t, _ in p["spread"]], [1.0, 2.0, 3.0, 4.0]); self.assertIsNotNone(p["frame"]); self.assertEqual(len(p["frames"]), 3)
        self.assertEqual([len(R.probe(self.short)["spread"])], [1])                                   # under 2 s: only the middle frame

    def test_max_over_frames_finds_the_late_frame(self):
        calls = []
        class Counting(ColourEmbedder):
            def images(self, frames): calls.append(len(frames)); return super().images(frames)
        beats = [{"beat": 0, "target": "red thing", "query": "q", "alts": []}]
        cands = [{"id": "late", "fetch": self.late}, {"id": "late2", "fetch": self.late}]
        rec, chosen = R.match(beats, lambda q, n, b: [dict(c) for c in cands], lambda c: R.probe(c["fetch"]), Counting(), 0.5, log=lambda m: None, pool=12)
        c = rec["0"]["candidates"][0]
        self.assertEqual(calls, [8]); self.assertGreater(c["score"], 0.9)                             # one embedder call for both clips' four frames
        self.assertEqual(len(c["scores"]), 4); self.assertEqual(c["scores"][:3], [0.0, 0.0, 0.0]); self.assertEqual(c["best_t"], 4.0)
        self.assertEqual(c["score"], c["scores"][3]); self.assertEqual(len(R.match.pool["beats"]["0"]["candidates"][0]["vecs"]), 4)
        again = R.rescore(R.match.pool, ColourEmbedder(), 0.5)                                         # the pool keeps every frame: rescore takes the max too
        self.assertEqual(again["0"]["score"], rec["0"]["score"]); self.assertEqual(again["0"]["candidates"][0]["best_t"], 4.0)
        old = json.loads(json.dumps(R.match.pool))
        for e in old["beats"]["0"]["candidates"]: e.pop("vecs"); e.pop("vec_ts")
        self.assertGreater(R.rescore(old, ColourEmbedder(), 0.5)["0"]["score"], 0.9)                  # old pools (one "vec") still work

    def test_window_is_centred_on_best_t_and_stays_inside_the_clip(self):
        from engine.providers.footage import stock
        self.assertEqual(stock.window_start(10, 2.6, 8.0), 6.7); self.assertEqual(stock.window_start(10, 2.6, 9.9), 7.4)
        self.assertEqual(stock.window_start(10, 2.6, 0.2), 0.0); self.assertEqual(stock.window_start(10, 2.6), 3.7); self.assertEqual(stock.window_start(2, 2.6, 1.9), 0.0)

    def test_cut_centres_on_best_t(self):
        from engine import reframe
        p = providers.get("footage", {"provider": "stock"}, None); starts = []; old = reframe.reframe
        reframe.reframe = lambda src, out, need, det, start=0, **kw: starts.append(round(start, 2)) or {}
        p.people_detector = lambda: None
        try:
            for best_t in (8.0, None):
                c = {"id": "x", "source": "Fixture", "fetch": "file://" + self.late, "duration": 5.0, "best_t": best_t}
                os.makedirs(os.path.join(self.tmp, "o"), exist_ok=True); self.assertTrue(p.cut(c, 2.0, os.path.join(self.tmp, "o", "00.mp4")))
        finally: reframe.reframe = old
        self.assertEqual(starts, [3.0, 1.5])                                                          # best_t 8 > the clip: clamped to the end window; none: the middle


class Targets(unittest.TestCase):
    def test_subject_ok(self):
        self.assertTrue(R.subject_ok("wind turbines rotating in a field", "turbine")); self.assertTrue(R.subject_ok("wind turbine in a field", "turbines"))
        self.assertTrue(R.subject_ok("steam locomotive pulling a train", "locomotive")); self.assertTrue(R.subject_ok("glasses on a table", "glass"))
        self.assertFalse(R.subject_ok("clouds over a field", "rocket")); self.assertFalse(R.subject_ok("rocketship", "rocket"))
        self.assertFalse(R.subject_ok("jelly in a jar", "jellyfish")); self.assertTrue(R.subject_ok("a honey bee on a flower", "honey bee")); self.assertFalse(R.subject_ok("a bee", "honey bee"))
        self.assertFalse(R.subject_ok("rocket launch", "")); self.assertFalse(R.subject_ok("rocket launch", None))                    # a missing subject is a failure

    def test_valid_scenes_are_untouched(self):
        scenes = [{"target": "wind turbines rotating in a field", "subject": "Turbine", "shot": {"query": "wind turbine"}}]; logs = []
        ch = R.validate_targets(scenes, log=logs.append)
        self.assertEqual(ch, [])   # nothing to change; the subject is only normalised to lower case
        self.assertEqual(scenes[0]["target"], "wind turbines rotating in a field"); self.assertEqual(scenes[0]["subject"], "turbine")      # the subject is normalised: lower case

    def test_missing_subject_is_regenerated_in_one_batch(self):
        scenes = [{"target": "clouds over a city park", "subject": "rocket", "shot": {"query": "rocket launch"}}, {"target": "a calm lake", "shot": {"query": "lake"}},
                  {"target": "elephant walking", "subject": "elephant", "shot": {"query": "elephant"}}]
        calls = []
        def regen(failing): calls.append([f["beat"] for f in failing]); return {0: {"subject": "rocket", "target": "Rocket lifting off from a launch pad"}, 1: {"subject": "lake", "target": "calm lake at dawn"}}
        logs = []; ch = R.validate_targets(scenes, ["Cell Shock"], regen, log=logs.append)
        self.assertEqual(calls, [[0, 1]]); self.assertEqual(scenes[0]["target"], "rocket lifting off from a launch pad"); self.assertEqual(scenes[1]["subject"], "lake")
        self.assertEqual([(c["beat"], c["how"]) for c in ch], [(0, "regenerated"), (1, "regenerated")]); self.assertEqual(len(logs), 2)
        self.assertEqual(ch[0]["before"], "clouds over a city park"); self.assertEqual(ch[0]["after"], "rocket lifting off from a launch pad")

    def test_regenerate_failing_twice_falls_back_to_the_prefix(self):
        scenes = [{"target": "clouds over a city park", "subject": "rocket", "shot": {"query": "x"}}]; n = []
        def regen(failing): n.append(1); return {0: {"subject": "rocket", "target": "sky over trees"}}
        ch = R.validate_targets(scenes, regenerate=regen, log=lambda m: None)
        self.assertEqual(len(n), 2); self.assertEqual(scenes[0]["target"], "rocket sky over trees"); self.assertEqual(ch[0]["how"], "subject prefixed")
        def boom(failing): raise RuntimeError("down")
        s2 = [{"target": "clouds", "subject": "rocket"}]; R.validate_targets(s2, regenerate=boom, log=lambda m: None); self.assertEqual(s2[0]["target"], "rocket clouds")

    def test_no_regenerate_heuristic_uses_the_last_word_of_the_query(self):
        scenes = [{"target": "slow moving water at dusk", "shot": {"query": "river waterfall"}}, {"target": "bright open sky"}]
        ch = R.validate_targets(scenes, log=lambda m: None)
        self.assertEqual((scenes[0]["subject"], scenes[0]["target"]), ("waterfall", "waterfall slow moving water at dusk")); self.assertEqual(ch[0]["how"], "subject from shot query, then prefixed")
        self.assertEqual((scenes[1]["subject"], scenes[1]["target"]), ("sky", "bright open sky"))      # last word of the target when there is no query; already contains it
        long = [{"target": "one two three four five six seven eight nine ten eleven twelve", "subject": "rocket"}]; R.validate_targets(long, log=lambda m: None)
        self.assertLessEqual(len(long[0]["target"].split()), 12); self.assertTrue(long[0]["target"].startswith("rocket "))

    def test_synthetic_run_beats_all_pass(self):
        sys.path.insert(0, os.path.join(ROOT, "tests")); import make_synthetic_run as M
        self.assertEqual(len(M.BEATS), 10)
        for text, target, q, subject in M.BEATS: self.assertTrue(R.subject_ok(target, subject), (target, subject))


class Pipeline(unittest.TestCase):
    def test_threshold_rule_and_calibrate_keeps_the_hand_set_value(self):
        old = R.CALIBRATION; tmp = tempfile.mkdtemp(); R.CALIBRATION = os.path.join(tmp, "c.json")
        try:
            json.dump({"model": "m", "default": .21, "threshold": .32}, open(R.CALIBRATION, "w"))
            self.assertEqual(R.threshold_for({}, "m"), .32); self.assertEqual(R.threshold_for({"clip_threshold": .26}, "m"), .26)
            json.dump({"model": "m", "default": .21}, open(R.CALIBRATION, "w")); self.assertEqual(R.threshold_for({}, "m"), .21)
            json.dump({"model": "m", "default": .21, "threshold": .32, "threshold_note": "by hand"}, open(R.CALIBRATION, "w"))
            from tests.test_retrieval import COLOURS
            names = list(COLOURS); pairs = [{"clip": n, "target": f"{n} thing"} for n in names]
            res = R.calibrate(pairs, ColourEmbedder(), lambda p: Image.new("RGB", (8, 8), COLOURS[p["clip"]]), out=R.CALIBRATION)
            saved = json.load(open(R.CALIBRATION)); 
            self.assertEqual((saved["threshold"], saved["threshold_note"]), (.32, "by hand")); self.assertEqual(saved["at_threshold"]["threshold"], .32)
            self.assertIn("miss_rate", saved["at_threshold"]); self.assertIn("false_positive_rate", saved["at_threshold"])
        finally: R.CALIBRATION = old; shutil.rmtree(tmp)

    def test_shipped_calibration_threshold_is_the_p10(self):
        cal = json.load(open(R.CALIBRATION)); self.assertEqual(cal["threshold"], cal["default"]); self.assertEqual(cal["threshold"], cal["matched"]["p10"]); self.assertIn("p10", cal["threshold_note"])
        under = sum(1 for r in cal["pairs"] if r["score"] < cal["threshold"]); self.assertEqual(under, len(cal["misses"])); self.assertAlmostEqual(under / cal["matched"]["n"], 0.10, delta=0.02)
        self.assertEqual(cal["at_threshold"]["threshold"], cal["threshold"]); self.assertEqual(cal["at_threshold"]["miss_rate"], round(under / cal["matched"]["n"], 4))

    def test_find_looks_only_at_the_cut_when_the_brain_can_look(self):
        tmp = tempfile.mkdtemp()
        try:
            lib = os.path.join(tmp, "lib"); os.makedirs(lib); cat = []
            for k, rgb in enumerate([(220, 30, 30), (225, 35, 35)]):
                path = os.path.join(lib, f"red-{k}.mp4"); make_clip(path, rgb)
                cat.append({"id": f"fx:red-{k}", "source": "Fixture", "title": f"red {k}", "author": "t", "license": "CC0", "url": "file://" + path, "fetch": "file://" + path})
            prompts = []; judged = []
            class Brain:
                def look(self, prompt, images):
                    prompts.append((prompt, len(images)))
                    return json.dumps({"frames": [{"things": ["red thing"], "seen": "red thing", "watermark": None}] * len(images), "watermark_present": False, "watermark_confidence": 0, "watermark_what": ""})
                def ask(self, system, prompt, role="writer", search=False, max_tokens=6000, json_mode=False):
                    judged.append(prompt); return json.dumps({"frames": [{"subject_visible": "clearly", "score": 0.9}] * 3})
            def find(brain, name):
                p = providers.get("footage", {"provider": "stock", "candidates": 12}, None); p.s_wikimedia = lambda q, n: [dict(c) for c in cat][:n]; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
                work = os.path.join(tmp, name); os.makedirs(work)
                p.find([{"text": "x", "target": "red thing", "subject": "thing"}], [2.0], work, brain=brain, log=lambda m: None, threshold=0.5, embedder=ColourEmbedder())
                return p.retrieval["0"]
            with unittest.mock.patch.dict(os.environ, {}): 
                for k in ("GEMINI_API_KEY", "OPENAI_COMPAT_API_KEY", "ANTHROPIC_API_KEY"): os.environ.pop(k, None)
                rec = find(Brain(), "a"); win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"])
                self.assertEqual((len(prompts), prompts[0][1], len(judged)), (1, 3, 1))                          # was: a source-frame look, a source-frame watermark look, then the cut look
                self.assertEqual((win["vision"]["action"], win["vision"]["ok_frames"]), ("ok", 3)); self.assertIsNotNone(win["best_t"]); self.assertEqual(len(win["scores"]), 4)
                self.assertNotIn("red thing", prompts[0][0]); self.assertIn("red thing", judged[0])
                rec = find(object(), "b"); win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"])
                self.assertEqual(win["vision"]["unchecked"], "no vision model available"); self.assertIsNotNone(rec["chosen"])
        finally: shutil.rmtree(tmp)

    def test_find_rejects_a_clip_whose_cut_lacks_the_subject(self):
        tmp = tempfile.mkdtemp()
        try:
            lib = os.path.join(tmp, "lib"); os.makedirs(lib); cat = []
            for k, rgb in enumerate([(220, 30, 30), (225, 35, 35), (230, 40, 40)]):
                path = os.path.join(lib, f"red-{k}.mp4"); make_clip(path, rgb)
                cat.append({"id": f"fx:red-{k}", "source": "Fixture", "title": f"red {k}", "author": "t", "license": "CC0", "url": "file://" + path, "fetch": "file://" + path})
            cuts = []
            class Brain:
                def look(self, prompt, images):
                    cuts.append(len(images)); thing = "sky" if len(cuts) == 1 else "red thing"   # the cut clip: the first candidate's cut shows only sky, the next one's shows the subject
                    return json.dumps({"frames": [{"things": [thing], "seen": thing, "watermark": None}] * len(images), "watermark_present": False, "watermark_confidence": 0, "watermark_what": ""})
                def ask(self, system, prompt, role="writer", search=False, max_tokens=6000, json_mode=False):
                    if "frame 1:" in prompt: ok = "red thing" in prompt.split("The shot should show")[0]; c = "clearly" if ok else "no"; return json.dumps({"frames": [{"subject_visible": c, "score": 0.9 if ok else 0.1}] * 3})
                    return '{"subject_visible": "clearly", "score": 0.9}'
            p = providers.get("footage", {"provider": "stock", "candidates": 12}, None); p.s_wikimedia = lambda q, n: [dict(c) for c in cat][:n]; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
            work = os.path.join(tmp, "w"); os.makedirs(work); logs = []
            p.find([{"text": "x", "target": "red thing", "subject": "thing"}], [2.0], work, brain=Brain(), log=logs.append, threshold=0.5, embedder=ColourEmbedder())
            rec = p.retrieval["0"]; by = {c["id"]: c for c in rec["candidates"]}; first = next(c for c in rec["candidates"] if c.get("rejected") == "not confirmed after cut")
            self.assertEqual(first["rejected"], "not confirmed after cut"); self.assertEqual(first["vision"]["action"], "reject"); self.assertEqual(first["vision"]["ok_frames"], 0)
            win = by[rec["chosen"]]; self.assertNotEqual(win["id"], first["id"]); self.assertEqual(win["vision"]["action"], "ok"); self.assertEqual(win["vision"]["ok_frames"], 3)
            self.assertEqual(cuts, [3, 3]); self.assertTrue(os.path.exists(os.path.join(work, "clips", "00.mp4")))   # the rejected cut was deleted; the winner's cut is in its place
            self.assertTrue(any("not confirmed after cut" in m for m in logs), logs)
        finally: shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
