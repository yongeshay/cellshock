"""A profile made in the Studio has no `colors` or `bg`. Its brand must still render the explainer path and the footage path.
Drives the real Reel.frame() (background, overlays, captions, chrome) for one frame of each; does not encode video or mix audio."""
import os, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import profiles          # noqa: E402
from engine.reel import render as R   # noqa: E402

STUDIO = {"id": "test-dental", "name": "Test Dental", "tagline": "your smile, explained", "accent": "#e11d48", "rules": [], "banned": []}
WORDS = [{"word": w, "start": .1 * k, "end": .1 * k + .09} for k, w in enumerate("Floss every day or lose teeth fast".split())]
OVERLAYS = [{"type": "title", "text": "TEETH", "cue": "Floss"}, {"type": "pill", "text": "DAILY", "color": "teal", "cue": "every"},
            {"type": "tag", "text": "FACT", "color": "sky", "cue": "day"}, {"type": "pulse", "color": "pink", "cue": "lose"},
            {"type": "counter", "steps": [{"text": "1", "cue": "Floss"}], "color": "pink"},
            {"type": "list", "items": [{"text": "floss", "mark": "v", "cue": "Floss"}, {"text": "skip", "mark": "x", "cue": "every"}, {"text": "rinse", "mark": ">", "cue": "day"}]},
            {"type": "end", "cue": "Floss", "cue2": "every"}]


def px(im, col, tol=14):
    """Count pixels of im within tol of col (sampled every 3rd pixel)."""
    c = im.convert("RGB").resize((360, 640)).getdata()
    return sum(1 for p in c if max(abs(a - b) for a, b in zip(p, col)) <= tol)


class StudioProfileRenders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); os.makedirs(f"{cls.tmp.name}/clips")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=10:duration=1", "-pix_fmt", "yuv420p",
                        f"{cls.tmp.name}/clips/01.mp4"], check=True)
        cls.p = profiles.normalize(STUDIO, "test-dental"); cls.brand = profiles.brand(cls.p)
        scenes = [{"overlays": OVERLAYS}, {"overlays": [{"type": "pill", "text": "CLIP", "color": "lime", "cue": "Floss"}]}]
        cls.r = R.Reel(cls.tmp.name, scenes, [WORDS, WORDS], [1.0, 1.0], cls.brand, {"fps": 10}, None)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_brand_has_defaults(self):
        self.assertNotIn("colors", STUDIO); self.assertNotIn("bg", STUDIO)
        self.assertEqual(set(self.brand["colors"]), {"teal", "lime", "pink", "sky", "white"})
        self.assertEqual(self.brand["colors"]["teal"], "#e11d48")
        self.assertEqual(len(self.brand["bg"]), 2)
        self.assertEqual(len({self.brand["colors"][k] for k in ("lime", "pink", "sky")}), 3)   # ticks, crosses, arrows stay distinct

    def test_existing_colors_win(self):
        b = profiles.brand(profiles.normalize({**STUDIO, "colors": {"lime": "#112233"}, "bg": ["#000001", "#000002"]}, "x"))
        self.assertEqual(b["colors"]["lime"], "#112233"); self.assertEqual(b["bg"], ["#000001", "#000002"]); self.assertIn("pink", b["colors"])

    def test_explainer_frame(self):
        im = self.r.frame(0, 0.9)
        self.assertEqual(im.size, (R.W, R.H))
        self.assertEqual(self.r.color("pink"), R.hexrgb("#f472b6")); self.assertNotEqual(self.r.color("pink"), self.r.accent)
        self.assertGreater(px(im, R.hexrgb("#bef264")), 20)   # lime tick
        self.assertGreater(px(im, R.hexrgb("#f472b6")), 20)   # pink cross / counter
        self.assertGreater(px(im, R.hexrgb("#e11d48")), 20)   # accent: chrome, pill, name
        bg = self.r.base.getpixel((5, 5)); self.assertGreater(sum(bg), 20); self.assertLess(max(bg), 80)   # dark, tinted, not black

    def test_footage_frame(self):
        self.assertIn(1, self.r.clips)
        self.r.clip_frame = self.r._load_clip(self.r.clips[1])[0]
        try: im = self.r.frame(1, 0.9)
        finally: self.r.clip_frame = None
        self.assertEqual(im.size, (R.W, R.H))
        self.assertGreater(px(im, R.hexrgb("#bef264")), 20)   # lime CLIP pill from brand colours
        self.assertGreater(px(im, R.hexrgb("#e11d48")), 20)   # chrome name pill / progress bar in accent

    def test_minimal_footage_frame(self):
        self.r.minimal = True; self.r.clip_frame = self.r._load_clip(self.r.clips[1])[0]
        try: im = self.r.frame(1, 0.9)
        finally: self.r.minimal = False; self.r.clip_frame = None
        self.assertEqual(im.size, (R.W, R.H))


if __name__ == "__main__":
    unittest.main()
