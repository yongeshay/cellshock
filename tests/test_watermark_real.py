"""The real vision model on the two watermarked clips from live run run-010. The model needs a key that only GitHub Actions has,
so the `watermarks` stage runs there and records its answers in runs/_watermark.json; this test reads that record."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image            # noqa: E402
from engine import watermark as WM  # noqa: E402


class RealModelOnTheKnownClips(unittest.TestCase):
    """The real vision model's verdict on the two watermarked clips from run-010, recorded by the `watermarks` stage on GitHub Actions."""
    def test_fixture_frames_exist(self):
        for n in ("pathe", "tiktok"):
            for k in range(3): Image.open(os.path.join(ROOT, "tests", "fixtures", "watermark", f"{n}-{k}.jpg")).verify()

    def test_recorded_result_catches_both_known_clips(self):
        rec = json.load(open(os.path.join(ROOT, "runs", "_watermark.json")))
        known = {r["clip"]: r for r in rec["clips"] if r["expected"]}
        self.assertEqual(set(known), {"pathe", "tiktok"})
        for name, r in known.items():
            self.assertNotIn("error", r, name); self.assertTrue(r["present"], name); self.assertGreater(r["confidence"], WM.CONFIDENCE, name)
            self.assertIn(r["action"], ("reject", "crop"), name)
        self.assertEqual(rec["errors"], 0)


if __name__ == "__main__":
    unittest.main()
