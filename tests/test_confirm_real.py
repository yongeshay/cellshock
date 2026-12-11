"""The real vision model on the regression and control clips for the footage confirm check. The model needs a key that only GitHub Actions has,
so the `confirm` stage runs there and records its answers in runs/_confirm.json; this test reads that record."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image            # noqa: E402
from engine import confirm as CF  # noqa: E402

REGRESSIONS = ("rocket-clouds", "turbines-field")
CONTROLS = ("jellyfish", "locomotive", "waves")


def load_record():
    with open(os.path.join(ROOT, "runs", "_confirm.json")) as f: return json.load(f)


class RealModelOnTheConfirmClips(unittest.TestCase):
    """The real vision model's verdicts on the regression and control clips, recorded by the `confirm` stage on GitHub Actions."""
    def test_fixture_frames_exist(self):
        for n in REGRESSIONS + CONTROLS:
            for k in range(3): Image.open(os.path.join(ROOT, "tests", "fixtures", "confirm", f"{n}-{k}.jpg")).verify()

    def test_recorded_threshold_is_the_engine_threshold(self):
        rec = load_record()
        self.assertEqual(rec["threshold"], CF.CONFIRM)

    def test_regressions_are_rejected_on_every_readable_frame(self):
        rec = load_record()
        for name in REGRESSIONS:
            rows = [r for r in rec["rows"] if r["case"] == name]
            mid = [r for r in rows if r["frame"] == 1]
            self.assertEqual(len(mid), 1, name)
            self.assertNotIn("error", mid[0], name)
            self.assertEqual(mid[0]["action"], "reject", name)
            self.assertLess(mid[0]["score"], CF.CONFIRM, name)
            for r in rows:
                if "error" not in r:
                    self.assertEqual(r["action"], "reject", f"{name} frame {r['frame']}")

    def test_controls_are_accepted_on_the_middle_frame(self):
        rec = load_record()
        for name in CONTROLS:
            mid = [r for r in rec["rows"] if r["case"] == name and r["frame"] == 1]
            self.assertEqual(len(mid), 1, name)
            self.assertNotIn("error", mid[0], name)
            self.assertEqual(mid[0]["action"], "ok", name)
            self.assertGreaterEqual(mid[0]["score"], CF.CONFIRM, name)

    def test_recorded_counts_match_the_cases(self):
        rec = load_record()
        self.assertEqual(rec["regressions_rejected"], rec["regressions"])
        self.assertEqual(rec["regressions"], 2)
        self.assertEqual(rec["controls_accepted"], rec["controls"])
        self.assertEqual(rec["controls"], 3)

    def test_every_readable_row_has_blind_descriptions(self):
        rec = load_record()
        for r in rec["rows"]:
            if "error" not in r:
                self.assertTrue(r.get("things"), f"{r['case']} frame {r['frame']}")


if __name__ == "__main__":
    unittest.main()
