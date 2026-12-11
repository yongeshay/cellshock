"""The real vision models on the frozen 40-pair set (calibration/fixed40/pairs.json) for the footage frame check: does this frame show the shot target (its subject noun)?
The model keys exist only on GitHub Actions, so the `accuracy` stage runs there, records each pair's answer in runs/_accuracy.json, and this test reads that record.
90% is the gate: below it the check must not be used."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402

FIXED = os.path.join(ROOT, "calibration", "fixed40")
GATE = 0.90


def load_pairs():
    with open(os.path.join(FIXED, "pairs.json")) as f: return json.load(f)["pairs"]


def load_record():
    with open(os.path.join(ROOT, "runs", "_accuracy.json")) as f: return json.load(f)


class RealModelOnTheFixed40(unittest.TestCase):
    """The real vision models' answers on the frozen 40 pairs, recorded by the `accuracy` stage on GitHub Actions."""
    def test_record_rows_match_the_frozen_pairs(self):
        rec = load_record()
        pairs = load_pairs()
        self.assertEqual(len(rec["rows"]), 40)
        self.assertEqual([r["id"] for r in rec["rows"]], [p["id"] for p in pairs])

    def test_no_errors(self):
        self.assertEqual(load_record()["errors"], 0)

    def test_accuracy_meets_the_gate_and_matches_the_counts(self):
        rec = load_record()
        self.assertEqual(rec["pairs"], 40)
        self.assertGreaterEqual(rec["accuracy"], GATE)
        self.assertAlmostEqual(rec["accuracy"], rec["correct"] / rec["pairs"])

    def test_by_expected_has_20_good_and_20_bad(self):
        by = load_record()["by_expected"]
        for k in ("good", "bad"):
            self.assertEqual(by[k]["n"], 20, k)

    def test_every_row_has_things_and_a_provider(self):
        for r in load_record()["rows"]:
            self.assertTrue(r.get("things"), r["id"])
            self.assertTrue(r.get("provider"), r["id"])

    def test_frame_files_exist_and_open(self):
        pairs = load_pairs()
        self.assertEqual(len(pairs), 40)
        for p in pairs:
            Image.open(os.path.join(FIXED, p["frame"])).verify()

    def test_pairs_are_balanced_across_five_niches(self):
        pairs = load_pairs()
        niches = {p["niche"] for p in pairs}
        self.assertEqual(len(niches), 5)
        for n in niches:
            for exp in ("good", "bad"):
                count = sum(1 for p in pairs if p["niche"] == n and p["expected"] == exp)
                self.assertEqual(count, 4, f"{n} {exp}")


if __name__ == "__main__":
    unittest.main()
