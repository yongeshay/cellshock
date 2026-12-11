"""Fixture-based media check: the profile accent and name reach rendered infographic frames."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine.reel import infographic as I  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "ig")


def has_colour(im, box, rgb, tol=12):
    """True if any pixel in box (x0, y0, x1, y1) is within tol of rgb."""
    x0, y0, x1, y1 = box
    return any(max(abs(a - b) for a, b in zip(im.getpixel((x, y)), rgb)) < tol for x in range(x0, x1, 2) for y in range(y0, y1, 2))


def frame(accent, brand, t):
    spec = {"brand": brand, "tagline": "x", "accent": accent, "auto_layout": True, "scenes": json.load(open(os.path.join(FIX, "scenes.json")))}
    g = I.Infographic(spec, I.Story(FIX), "light"); g._seen = set()   # render() normally sets this
    return g.frame(t).convert("RGB")


class AccentInFrames(unittest.TestCase):
    def test_accent_rule_and_follow_tag(self):
        T = I.themed(I.THEMES["light"], "light", "#e11d48")
        self.assertGreaterEqual(I.contrast(T["teal"], T["bg"]), 3.0)
        im = frame("#e11d48", "Test Dental", 1.5)
        self.assertTrue(has_colour(im, (100, 400, 280, 480), T["teal"]))   # accent rule under the scene header
        self.assertTrue(has_colour(im, (90, 190, 400, 230), T["teal"]))    # "TEST DENTAL · DATA" header
        im2 = frame("#e11d48", "Test Dental", I.Story(FIX).starts[1] + 1.2)
        self.assertTrue(has_colour(im2, (380, 1515, 700, 1600), T["teal"]))   # FOLLOW tag pill on the last line

    def test_default_accent_keeps_tuned_theme(self):
        self.assertEqual(I.themed(I.THEMES["light"], "light", "#5eead4"), I.THEMES["light"])
        im = frame("#5eead4", "Any", 1.5)
        self.assertTrue(has_colour(im, (100, 400, 280, 480), I.THEMES["light"]["teal"]))
        self.assertFalse(has_colour(im, (100, 400, 280, 480), I.themed(I.THEMES["light"], "light", "#e11d48")["teal"]))


if __name__ == "__main__":
    unittest.main()
