"""The clinical accuracy set (10 clinical10 positives + 8 good and 8 bad biotech-lab / health-medicine pairs of fixed40 = 26) and the `accuracy` stage that runs both sets. No network."""
import json, os, shutil, sys, tempfile, unittest
from collections import Counter
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402
from engine import accuracy, pipeline  # noqa: E402


class ClinicalSet(unittest.TestCase):
    def test_builds_26_pairs_with_unique_ids_and_openable_frames(self):
        pairs = accuracy.clinical_pairs()
        self.assertEqual(len(pairs), 26); self.assertEqual(len({p["id"] for p in pairs}), 26)
        self.assertEqual(Counter((p["set"], p["expected"]) for p in pairs), {("clinical10", "good"): 10, ("fixed40", "good"): 8, ("fixed40", "bad"): 8})
        self.assertTrue(all(p["niche"] in ("biotech-lab", "health-medicine") for p in pairs))
        for p in pairs:
            with Image.open(os.path.join(p["folder"], p["frame"])) as im: im.load()


class Stage(unittest.TestCase):
    def test_accuracy_stage_writes_both_files(self):
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp)
        def fake_check(vis, pair, folder=None):
            return {"id": pair["id"], **({"set": pair["set"]} if pair.get("set") else {}), "niche": pair.get("niche"), "expected": pair["expected"], "predicted": pair["expected"], "subject": "ok",
                    "target": pair["target"], "things": [], "ok_frames": 3, "provider": "stand-in"}
        fake_vis = mock.Mock(); lines = []
        with mock.patch.object(accuracy, "OUT", os.path.join(tmp, "_accuracy.json")), mock.patch.object(accuracy, "CLINICAL_OUT", os.path.join(tmp, "_accuracy_clinical.json")), \
             mock.patch.object(accuracy, "check_pair", fake_check), mock.patch("engine.vision.Vision", lambda *a, **k: fake_vis), mock.patch("engine.providers.get", lambda *a: None), \
             mock.patch("builtins.print", lambda *a: lines.append(" ".join(map(str, a)))):
            pipeline.do_accuracy()
        fixed = json.load(open(os.path.join(tmp, "_accuracy.json"))); clin = json.load(open(os.path.join(tmp, "_accuracy_clinical.json")))
        self.assertEqual((fixed["pairs"], fixed["correct"], clin["pairs"], clin["correct"], clin["accuracy"]), (40, 40, 26, 26, 1.0))
        self.assertEqual(clin["by_expected"], {"good": {"n": 18, "correct": 18}, "bad": {"n": 8, "correct": 8}}); self.assertEqual(clin["errors"], 0)
        self.assertTrue(all(r["set"] in ("clinical10", "fixed40") for r in clin["rows"])); self.assertTrue(all("set" not in r for r in fixed["rows"]))
        self.assertIn("cost", clin); self.assertEqual(len(lines), 2); self.assertTrue(lines[1].startswith("clinical accuracy 26/26"))


if __name__ == "__main__": unittest.main()
