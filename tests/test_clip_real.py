"""Real CLIP, no stand-in: the pinned open_clip ViT-B/32 with its real weights, on five fixed target/clip pairs.
The scores were measured with the versions pinned in requirements.txt; each must stay inside its band.
Run: python -m unittest discover -s tests   (the first run downloads the 605 MB weights into the models cache)"""
import os, sys, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import retrieval as R  # noqa: E402

FX = os.path.join(ROOT, "tests", "fixtures")
PAIRS = [("reframe_adv/05-animal.mp4", "dog sitting next to a bicycle", 0.4262),
         ("reframe_adv/06-product.mp4", "plastic water bottles on a white table", 0.2904),
         ("reframe/19-worker.mp4", "worker in an orange safety vest and yellow hard hat", 0.2730),
         ("reframe/02-woman-closeup.mp4", "woman with long dark hair looking at the camera", 0.3097),
         ("reframe_adv/07-low-angle.mp4", "man riding a segway on a brick street", 0.3384)]
BAND = 0.03


class RealClip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.emb = R.ClipEmbedder()
        cls.tv = cls.emb.texts([t for _, t, _ in PAIRS])
        cls.iv = cls.emb.images([R.probe(os.path.join(FX, f))["frame"] for f, _, _ in PAIRS])
        cls.m = [[R.cosine(t, v) for v in cls.iv] for t in cls.tv]

    def test_it_is_the_real_model(self):
        self.assertEqual(self.emb.name, "open_clip:ViT-B-32/laion2b_e16"); self.assertEqual(self.emb.kind, "open_clip")
        self.assertEqual((len(self.tv[0]), len(self.iv[0])), (512, 512))

    def test_matched_pairs_score_inside_their_bands(self):
        for i, (f, t, want) in enumerate(PAIRS):
            self.assertAlmostEqual(self.m[i][i], want, delta=BAND, msg=f"{t} / {f}: {self.m[i][i]:.4f}")

    def test_every_target_prefers_its_own_clip_by_a_clear_margin(self):
        for i, (f, t, _) in enumerate(PAIRS):
            others = [self.m[i][j] for j in range(len(PAIRS)) if j != i]
            self.assertGreater(self.m[i][i], max(others) + 0.05, t); self.assertLess(max(others), 0.24, t)

    def test_bands_against_the_calibrated_threshold(self):
        cal = R.calibrated(); self.assertEqual(cal["model"], self.emb.name)           # the threshold in the repo belongs to this model
        self.assertEqual(R.threshold_for({}, self.emb.name), cal["threshold"])
        above = sum(1 for i in range(len(PAIRS)) if self.m[i][i] >= cal["default"])
        self.assertGreaterEqual(above, 4)                                              # a 10th-percentile threshold lets most true matches through
        self.assertTrue(all(self.m[i][j] < cal["default"] for i in range(5) for j in range(5) if i != j))   # and none of the wrong ones

    def test_pack_roundtrip_keeps_the_score(self):
        self.assertAlmostEqual(R.cosine(self.tv[0], R.unpack(R.pack(self.iv[0]))), self.m[0][0], places=3)


if __name__ == "__main__":
    unittest.main()
