"""Contact sheet: tile n is taken at the middle of scene n, from the render's own timeline (not at fixed time steps)."""
import os, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image            # noqa: E402
from engine import contact as C  # noqa: E402

COLOURS = [(220, 30, 30), (30, 200, 40), (30, 40, 220), (230, 220, 30), (220, 30, 220), (30, 220, 220)]
DURS = [3.0, 0.6, 2.5, 0.5, 0.7, 2.7]          # uneven on purpose: fixed steps would miss the short scenes


def near(rgb): return min(range(len(COLOURS)), key=lambda k: sum((a - b) ** 2 for a, b in zip(rgb, COLOURS[k])))


class SceneAligned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); t = cls.tmp.name; parts = []
        for k, (c, d) in enumerate(zip(COLOURS, DURS)):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x%02x%02x%02x:s=108x192:r=30:d=%s" % (*c, d),
                            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", f"{t}/s{k}.mp4"], check=True); parts.append(f"file 's{k}.mp4'\n")
        open(f"{t}/list.txt", "w").write("".join(parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", f"{t}/list.txt", "-c", "copy", f"{t}/v.mp4"], check=True)
        cls.video = f"{t}/v.mp4"; cls.tl = C.timeline([sum(DURS[:i]) for i in range(len(DURS))], DURS)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_timeline_and_midpoints(self):
        self.assertEqual(self.tl[1], {"scene": 1, "start": 3.0, "end": 3.6})
        self.assertEqual(C.midpoints(self.tl), [1.5, 3.3, 4.85, 6.35, 6.95, 8.65])

    def test_tile_n_shows_scene_n(self):
        out = f"{self.tmp.name}/sheet.jpg"; times = C.sheet(self.video, self.tl, out, cols=3, width=108, label=False)
        self.assertEqual(times, C.midpoints(self.tl))
        im = Image.open(out).convert("RGB"); self.assertEqual(im.size, (3 * 108, 2 * 192))
        tiles = [near(im.getpixel(((k % 3) * 108 + 54, (k // 3) * 192 + 96))) for k in range(6)]
        self.assertEqual(tiles, [0, 1, 2, 3, 4, 5])

    def test_fixed_time_steps_would_be_wrong_here(self):
        step = sum(DURS) / len(DURS)   # what the old ad-hoc sheet did: one frame every total/n seconds
        fixed = [near(C.frame_at(self.video, step * k + step / 2, 108).getpixel((54, 96))) for k in range(6)]
        self.assertNotEqual(fixed, [0, 1, 2, 3, 4, 5])

    def test_labels_and_cli(self):
        import json
        rec = f"{self.tmp.name}/run.json"; json.dump({"stages": {"render": {"output": {"versions": [{"name": "v1", "timeline": self.tl}]}}}}, open(rec, "w"))
        C.main([self.video, rec]); self.assertTrue(os.path.exists(f"{self.tmp.name}/v-sheet.jpg"))
        self.assertRaises(SystemExit, C.main, [self.video, os.path.join(ROOT, "runs", "run-009", "run.json")])


if __name__ == "__main__":
    unittest.main()
