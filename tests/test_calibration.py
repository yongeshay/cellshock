"""Calibration data checks: pairs.json, the frames, runs/_calibration.json, and a real-CLIP rescore of three pairs."""
import json, os, sys, unittest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import retrieval as R  # noqa: E402

NICHES = {"biotech-lab", "health-medicine", "animals-nature", "people-workplace", "sport-street-transport"}
CAL_DIR = os.path.join(ROOT, "calibration")
PAIRS = json.load(open(R.PAIRS))["pairs"]
CAL = json.load(open(R.CALIBRATION))


class PairsFile(unittest.TestCase):
    def test_enough_pairs_in_exactly_five_niches(self):
        self.assertGreaterEqual(len(PAIRS), 60); self.assertEqual({p.get("niche") for p in PAIRS}, NICHES)

    def test_frames_exist_open_and_are_unique(self):
        frames = [p["frame"] for p in PAIRS]
        self.assertEqual(len(frames), len(set(frames)))
        for f in frames:
            with Image.open(os.path.join(CAL_DIR, f)) as im: im.load()

    def test_targets_have_at_most_12_words(self):
        for p in PAIRS: self.assertLessEqual(len(p["target"].split()), 12, p["target"])


class StoredCalibration(unittest.TestCase):
    def test_counts_and_niches(self):
        self.assertEqual(CAL["matched"]["n"], len(PAIRS)); self.assertEqual(len(CAL["pairs"]), len(PAIRS))
        self.assertEqual(set(CAL["niches"]), NICHES)
        for n, d in CAL["niches"].items(): self.assertTrue(d["n"] > 0 and 0 <= d["false_positive_rate"] <= 1, n)
        self.assertTrue(0 <= CAL["false_positive_rate"] <= 1)

    def test_default_is_the_10th_percentile_of_the_stored_scores(self):
        self.assertAlmostEqual(CAL["default"], round(R.percentile([r["score"] for r in CAL["pairs"]], 10), 4), places=4)


class RealRescore(unittest.TestCase):
    def test_three_pairs_reproduce_their_stored_scores(self):
        emb = R.ClipEmbedder()   # no skip: if the real model cannot load this errors
        self.assertEqual(emb.name, CAL["model"])
        stored = {r["clip"]: r["score"] for r in CAL["pairs"]}
        for p in (PAIRS[0], PAIRS[len(PAIRS) // 2], PAIRS[-1]):
            img = Image.open(os.path.join(CAL_DIR, p["frame"])).convert("RGB")
            s = R.cosine(emb.texts([p["target"]])[0], emb.images([img])[0])
            self.assertAlmostEqual(s, stored[p["clip"]], delta=0.01, msg=p["clip"])


if __name__ == "__main__":
    unittest.main()
