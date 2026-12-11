"""Reframing to 9:16 around the subject. Run: python -m unittest discover -s tests
Window maths is tested on synthetic boxes; the media path runs over real clips in tests/fixtures/reframe (20 landscape
clips with a person) and tests/fixtures/reframe_adv (10 hard cases plus one empty frame)."""
import glob, os, shutil, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import reframe as R  # noqa: E402

FIX = sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "reframe", "*.mp4")))
ADV = sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "reframe_adv", "*.mp4")))
W, H = 1920, 1080
WW = H * 9 / 16   # 607.5: the widest 9:16 window in a 1080p frame


def info(path): return R.video_info(path)[:3]


def frame_at(path, t):
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", f"{d}/f.png"], capture_output=True)
        return Image.open(f"{d}/f.png").convert("RGB").copy()


class WindowMaths(unittest.TestCase):
    def test_window_is_largest_9x16(self):
        self.assertEqual(R.window_size(1920, 1080), (607.5, 1080.0)); self.assertEqual(R.window_size(1080, 2400), (1080.0, 1920.0))
        self.assertEqual(R.window_size(1080, 1920), (1080.0, 1920.0))

    def test_subject_fully_in_frame(self):
        s = (1200, 300, 1500, 800)                      # right of centre: a centre crop (656..1264) would cut it
        p = R.plan(W, H, s)
        self.assertEqual(p["mode"], "crop"); x, y, w, h = p["crop"]
        self.assertAlmostEqual(w / h, 9 / 16); self.assertEqual((w, h), (WW, 1080))
        self.assertAlmostEqual(x + w / 2, 1350)         # window centred on the subject
        self.assertTrue(R.contains(R.visible(p), s))
        self.assertFalse(R.contains((656.25, 0, 1263.75, 1080), s))

    def test_headroom_and_caption_room(self):
        p = R.plan(1080, 3000, (300, 1200, 800, 2000))  # tall source: the window can move up and down
        x, y, w, h = p["crop"]
        self.assertEqual(p["mode"], "crop"); self.assertEqual((w, h), (1080, 1920))
        self.assertGreaterEqual(1200 - y, R.HEAD * h - 1)            # at least 10% of the window above the subject
        self.assertGreaterEqual((y + h) - 2000, R.FOOT * h - 1)      # at least 25% below it for captions
        self.assertAlmostEqual((1200 - y) - R.HEAD * h, (y + h - 2000) - R.FOOT * h)   # spare room shared evenly
        self.assertEqual(R.plan(1080, 2400, (300, 1000, 800, 1800))["crop"][1], 480)    # and the window never leaves the frame

    def test_subject_half_out_of_frame(self):
        p = R.plan(W, H, (1700, 200, 2300, 900))        # half of it is beyond the right edge
        x, y, w, h = p["crop"]
        self.assertEqual(p["mode"], "crop"); self.assertAlmostEqual(x + w, W); self.assertGreaterEqual(x, 0)   # clamped inside the frame
        self.assertTrue(R.contains(R.visible(p), (1700, 200, 1920, 900)))                                   # every part that is in the frame is shown
        left = R.plan(W, H, (-300, 0, 200, 1080)); self.assertEqual(left["crop"][0], 0)
        self.assertEqual(R.plan(W, H, (2000, 0, 2400, 500))["mode"], "blur")                                # wholly outside: nothing to follow

    def test_subject_taller_than_window_pans_from_nearest_edge_to_centre_of_mass(self):
        s = (200, 100, 900, 2900)                       # 2800 tall in a 1080x3000 frame; the window is 1920 tall
        top = R.plan(1080, 3000, s, com=(540, 1200))    # most of the subject is nearer the top
        x, y, w, h = top["crop"]
        self.assertEqual(top["mode"], "pan"); self.assertEqual((x, w, h), (0, 1080, 1920))                  # fit to width
        self.assertEqual(y, 0); self.assertGreater(top["y_end"], y)                                         # starts at the top edge, moves down
        self.assertLess(abs((top["y_end"] + 0.425 * h) - 1200), 1)                                           # and ends centred on the centre of mass
        bottom = R.plan(1080, 3000, s, com=(540, 1800))  # most of it is nearer the bottom
        self.assertGreater(bottom["crop"][1], bottom["y_end"])                                              # starts at the bottom edge, moves up
        self.assertAlmostEqual(bottom["crop"][1] + h, 3000); self.assertLessEqual(bottom["y_end"] + h, 3000)
        self.assertTrue(R.contains(R.visible(bottom), (0, bottom["y_end"], 1080, 3000)))
        self.assertIn("min(t/", R.filtergraph(top, 3.0, 1080, 1920))

    def test_no_detection_is_centre_crop_over_blur(self):
        p = R.plan(W, H, None); x, y, w, h = p["crop"]
        self.assertEqual(p["mode"], "blur"); self.assertAlmostEqual(x + w / 2, W / 2); self.assertAlmostEqual(y + h / 2, H / 2)
        g = R.filtergraph(p, 3.0, 1080, 1920); self.assertIn("alphamerge", g); self.assertIn("overlay", g); self.assertNotIn("pad=", g)

    def test_subject_wider_than_window_keeps_full_width(self):
        s = (500, 200, 1400, 1000)                      # 900 wide, the window is 607 wide
        p = R.plan(W, H, s)
        self.assertEqual(p["mode"], "fit"); self.assertTrue(R.contains(R.visible(p), s)); self.assertIn("alphamerge", R.filtergraph(p, 3.0, 1080, 1920))

    def test_output_size_rules(self):
        self.assertEqual(R.out_size(1920, 1080), (1080, 1920))   # a 607 px window, straight to 1080x1920
        self.assertEqual(R.out_size(3840, 2160), (1080, 1920)); self.assertEqual(R.out_size(1080, 1920), (1080, 1920))
        self.assertEqual(R.out_size(1708, 960), (1080, 1920))    # a 540 px window
        self.assertEqual(R.out_size(1280, 720), (480, 854))      # a 405 px window is under 480: rendered 480 wide
        self.assertEqual(R.out_size(768, 432), (480, 854)); self.assertEqual(R.out_size(320, 240), (480, 854))

    def test_exactly_one_resample_in_every_mode(self):
        crop = R.plan(W, H, (900, 300, 1100, 900)); fit = R.plan(W, H, (500, 200, 1400, 1000)); blur = R.plan(W, H, None)
        pan = R.plan(1080, 3000, (200, 100, 900, 2900))
        self.assertEqual([p["mode"] for p in (crop, fit, blur, pan)], ["crop", "fit", "blur", "pan"])
        for p in (crop, fit, blur, pan): self.assertEqual(R.filtergraph(p, 2.0, 1080, 1920).count("scale="), 1, p["mode"])
        self.assertIn("scale=1080:1920", R.filtergraph(crop, 2.0, 1080, 1920))   # the crop window goes straight to the output size
        for p in (R.plan(W, H, (900, 300, 1100, 900)), R.plan(W, H, None), R.plan(1080, 3000, (200, 100, 900, 2900))):
            self.assertNotIn("fps=", R.filtergraph(p, 2.0, 1080, 1920))

    def test_sharp_layer_is_96_percent_and_feathered_24px(self):
        p = R.plan(W, H, (500, 200, 1400, 1000)); fw, fh = R.sharp_size(p, 1080, 1920)
        self.assertLessEqual(fw, 0.96 * 1080 + 2); self.assertGreaterEqual(fw, 0.96 * 1080 - 2); self.assertLess(fh, 0.96 * 1920)
        m = R.feather_mask(200, 120)
        self.assertEqual(m.getpixel((0, 60)), 0); self.assertEqual(m.getpixel((100, 0)), 0); self.assertEqual(m.getpixel((100, 60)), 255)
        self.assertEqual(m.getpixel((24, 60)), 255); self.assertTrue(100 < m.getpixel((12, 60)) < 160)   # a 24 px ramp

    def test_union_and_centre_of_mass(self):
        self.assertEqual(R.union([(10, 20, 30, 40), None, (5, 25, 20, 60)]), (5, 20, 30, 60)); self.assertIsNone(R.union([]))
        self.assertEqual(R.centre_of_mass([(0, 0, 10, 10), (0, 90, 10, 100)]), (5, 50))
        self.assertGreater(R.centre_of_mass([(0, 0, 10, 10), (0, 50, 30, 100)])[1], 60)   # the bigger box pulls it

    def test_shots_from_cuts(self):
        self.assertEqual(R.shots_from_cuts([], 3.0), [(0.0, 3.0)])
        self.assertEqual(R.shots_from_cuts([1.2], 3.0), [(0.0, 1.2), (1.2, 3.0)])
        self.assertEqual(R.shots_from_cuts([0.1, 1.2, 1.3, 2.9], 3.0), [(0.0, 1.2), (1.2, 3.0)])   # slivers are joined to a neighbour

    def test_pan_always_passes_over_heads_and_hands(self):
        s = (200, 100, 900, 2900); keep = (400, 100, 700, 400)                       # the head is at the top
        p = R.plan(1080, 3000, s, com=(540, 1800), keep=keep)                        # the pan starts at the bottom...
        self.assertGreater(p["crop"][1], p["y_end"]); self.assertTrue(R.contains(R.visible(p), keep))   # ...and travels up far enough to show the head
        q = R.plan(1080, 3000, s, com=(540, 1200), keep=(300, 2500, 500, 2800))      # hands low down, pan starts at the top
        self.assertTrue(R.contains(R.visible(q), (300, 2500, 500, 2800)))

    def test_window_leans_to_the_clearest_frames_but_keeps_the_subject(self):
        s = (800, 300, 1100, 800)
        self.assertLess(R.plan(W, H, s, centre=(900, 500))["crop"][0], R.plan(W, H, s, centre=(1000, 500))["crop"][0])
        far = R.plan(W, H, s, centre=(100, 500)); self.assertTrue(R.contains(R.visible(far), s))   # an aim point far away cannot push the subject out

    def test_track_is_a_five_sample_moving_average(self):
        boxes = [(x, 300, x + 100, 800) for x in (800, 840, 1000, 880, 920, 960, 900)]         # a jittery subject
        raw = [x + 50 - WW / 2 for x in (800, 840, 1000, 880, 920, 960, 900)]
        pos = R.track(boxes, W, H, WW, 1080)
        self.assertAlmostEqual(pos[3][0], sum(raw[1:6]) / 5); self.assertAlmostEqual(pos[0][0], sum(raw[0:3]) / 3)   # shorter at the ends
        self.assertLess(max(abs(a[0] - b[0]) for a, b in zip(pos, pos[1:])), max(abs(a - b) for a, b in zip(raw, raw[1:])))   # smoother than the raw aim

    def test_track_never_lets_the_subject_out_and_stays_in_frame(self):
        boxes = [(x, 300, x + 200, 800) for x in range(0, 1721, 215)]                           # crossing the whole frame, fast
        pos = R.track(boxes, W, H, WW, 1080)
        for (x, y), b in zip(pos, boxes):
            self.assertTrue(0 <= x <= W - WW and y == 0); self.assertTrue(R.contains((x, y, x + WW, y + 1080), b))
        gaps = R.track([boxes[0], None, None, boxes[6], None], W, H, WW, 1080)                   # frames with nothing found are bridged
        self.assertTrue(gaps[0][0] < gaps[1][0] < gaps[2][0] < gaps[3][0]); self.assertEqual(len(gaps), 5)
        self.assertEqual(R.track([None, None], W, H, WW, 1080), [((W - WW) / 2, 0.0)] * 2)

    def test_dead_zone_holds_the_window_on_a_static_subject(self):
        noise = [0, 3, -3, 2, -2, 3, -3, 1, -1, 3]
        boxes = [(900 + n, 300 - n, 1100 + n, 800 - n) for n in noise]                        # standing still, +/-3 px of pose jitter
        pos = R.track(boxes, W, H, WW, 1080)
        self.assertEqual(len(set(pos)), 1, pos); self.assertAlmostEqual(R.DEAD_ZONE, 0.015)

    def test_dead_zone_still_follows_a_drifting_subject(self):
        boxes = [(800 + 40 * i, 300, 1000 + 40 * i, 800) for i in range(10)]                  # 40 px per sample: far past 1.5% of 607 px
        pos = R.track(boxes, W, H, WW, 1080)
        self.assertGreater(pos[-1][0] - pos[0][0], 250)
        for (x, y), b in zip(pos, boxes): self.assertTrue(0 <= x <= W - WW); self.assertTrue(R.contains((x, y, x + WW, y + 1080), b))
        self.assertGreaterEqual(len(set(p[0] for p in pos)), 5)                               # it moves in steps, not once

    def test_pan_x_path_follows_the_subject_sideways(self):
        # with the current window rule a pan frame is as wide as the window, so there is never horizontal room: test the machinery with a narrower window
        pw, ph = 600.0, 1900.0; Wf = 1080
        cores = [(50 + 80 * i, 100, 550 + 80 * i, 2900) for i in range(6)]                       # 500 wide, drifts left to right
        per = [{"need": c, "core": c} for c in cores]; times = [0.05 + 0.5 * i for i in range(6)]
        xp = R.pan_x_path(per, times, Wf, pw, ph, 3.0)
        self.assertGreater(xp[-1][1], xp[0][1] + 200); self.assertEqual(xp[0][0], 0.0)
        self.assertTrue(all(0 <= x <= Wf - pw for _, x in xp))
        for (t, c) in zip(times, cores):
            x = next(v for tt, v in xp if abs(tt - t) < 1e-6); self.assertTrue(x - 1 <= c[0] and c[2] <= x + pw + 1, (t, x, c))
        still = [{"need": (300, 100, 800, 2900), "core": (300, 100, 800, 2900)}] * 6
        self.assertIsNone(R.pan_x_path(still, times, Wf, pw, ph, 3.0))
        g = R.filtergraph({"mode": "pan", "crop": (xp[0][1], 0, pw, ph), "y_end": 900, "x_path": xp}, 3.0, 1080, 1920)
        self.assertEqual(g.count("scale="), 1); self.assertIn("if(lt(", g.split("min(t/")[0]); self.assertIn("min(t/", g)

    def test_pan_plan_on_a_tall_frame_has_no_horizontal_room(self):
        fr = lambda boxes: [{"need": b, "core": b, "full": b} for b in boxes]
        boxes = [(100 + 100 * i, 100, 600 + 100 * i, 2900) for i in range(6)]                  # 2800 tall, 500 wide, drifting right in a 1080x3000 frame
        found = {"subject": R.union(boxes), "keep": R.union(boxes), "frames": fr(boxes), "com": None, "centre": None, "force_fit": False}
        p = R.plan_shot(1080, 3000, found, [0.05 + 0.5 * i for i in range(6)], 3.0)
        self.assertEqual(p["mode"], "pan"); self.assertEqual((p["crop"][0], p["crop"][2]), (0, 1080))   # the window is the frame's full width: x cannot move
        self.assertNotIn("x_path", p); self.assertNotIn("if(", R.filtergraph(p, 3.0, 1080, 1920).split("min(t/")[0])   # plain fixed x
        self.assertEqual(R.filtergraph(p, 3.0, 1080, 1920).count("scale="), 1)
        self.assertEqual(R.window_size(1080, 3000)[0], 1080)                                   # why: a pan needs W/H < 9:16, which makes the window as wide as the frame

    def test_wide_subject_can_pan_sideways_but_defaults_to_fit(self):
        pair = [(300, 200, 500, 900), (1100, 200, 1300, 900)]                                  # two people far apart: the core is 1000 px wide, the window 607
        per = [{"need": R.union(pair), "core": R.union(pair), "full": R.union(pair)}] * 3
        found = {"subject": R.union(pair), "keep": R.union(pair), "frames": per, "com": (700, 550), "centre": None, "force_fit": False}
        times = [0.05, 0.55, 1.05]
        self.assertEqual(R.plan_shot(W, H, found, times, 1.5)["mode"], "fit"); self.assertEqual(R.plan_shot(W, H, found, times, 1.5, wide="fit")["mode"], "fit")
        p = R.plan_shot(W, H, found, times, 1.5, wide="pan")
        self.assertEqual(p["mode"], "pan"); self.assertNotEqual(p["x_end"], p["crop"][0]); self.assertNotIn("y_end", p)
        for x in (p["crop"][0], p["x_end"]): self.assertTrue(0 <= x <= W - WW + 1e-6)
        self.assertEqual((p["crop"][2], p["crop"][3]), (WW, 1080)); self.assertTrue(R.contains(R.visible(p), R.union(pair)))   # the sweep passes over both people
        g = R.filtergraph(p, 1.5, 1080, 1920); self.assertEqual(g.count("scale="), 1); self.assertIn("min(t/", g.split(":")[3] + g.split(":")[2])
        self.assertNotIn("min(t/", g.split(":")[4].split(",")[0])                                  # y stays fixed
        com_left = dict(found, com=(400, 550)); com_right = dict(found, com=(1200, 550))
        pl, pr = R.plan_shot(W, H, com_left, times, 1.5, wide="pan"), R.plan_shot(W, H, com_right, times, 1.5, wide="pan")
        self.assertTrue(pl["crop"][0] < pl["x_end"] and pr["crop"][0] > pr["x_end"])             # starts at the nearer edge, sweeps across to cover the other person

    def test_tall_or_forced_subjects_ignore_the_wide_option(self):
        both = [(100, 50, 800, 1050), (900, 50, 1800, 1050)]
        mk = lambda boxes, **kw: {"subject": R.union(boxes), "keep": R.union(boxes), "frames": [{"need": b, "core": b, "full": b} for b in boxes], "com": None, "centre": None, "force_fit": False, **kw}
        for w in ("fit", "pan"):
            tall_wide = [(100, 100, 900, 2900)]                                                  # 800 wide and 2800 tall in a 1080x3000 frame
            self.assertEqual(R.plan_shot(1080, 3000, mk(tall_wide), [0.05], 1.0, wide=w), R.plan_shot(1080, 3000, mk(tall_wide), [0.05], 1.0))
            fo = mk(both, force_fit=True)
            self.assertEqual(R.plan_shot(W, H, fo, [0.05, 0.55], 1.0, wide=w)["mode"], "fit")
            self.assertEqual(R.plan_shot(W, H, fo, [0.05, 0.55], 1.0, wide=w), R.plan_shot(W, H, fo, [0.05, 0.55], 1.0))
        self.assertEqual(R.plan_shot(1080, 3000, mk([(100, 100, 900, 2900)]), [0.05], 1.0, wide="pan")["mode"], "pan")
        self.assertIn("y_end", R.plan_shot(1080, 3000, mk([(100, 100, 900, 2900)]), [0.05], 1.0, wide="pan"))   # still the vertical pan

    def test_path_expression_matches_path_at(self):
        path = [(0.05, 100.0, 0.0), (0.55, 300.0, 10.0), (1.05, 250.0, 0.0)]
        self.assertEqual(R.path_at(path, 0.0), (100.0, 0.0)); self.assertEqual(R.path_at(path, 9), (250.0, 0.0)); self.assertAlmostEqual(R.path_at(path, 0.3)[0], 200.0)
        e = R.path_expr([(q[0], q[1]) for q in path]); self.assertIn("clip(t,0.050,1.050)", e); self.assertEqual(e.count("if("), 2)
        g = R.filtergraph({"mode": "crop", "crop": (100, 0, WW, 1080), "path": path}, 1.2, 1080, 1920)
        self.assertEqual(g.count("scale="), 1); self.assertIn("if(lt(", g)
        still = R.filtergraph({"mode": "crop", "crop": (100, 0, WW, 1080), "path": [(0.05, 100, 0), (0.55, 100.4, 0)]}, 1.2, 1080, 1920)
        self.assertNotIn("if(", still)                                                           # a subject that stays put gets a plain crop

    def test_plan_shot_picks_the_mode(self):
        fr = lambda boxes: [{"need": b, "core": b, "full": b} for b in boxes]
        found = lambda boxes, **kw: {"subject": R.union(boxes), "keep": R.union(boxes), "frames": fr(boxes), "com": None, "centre": None, "force_fit": False, **kw}
        cross = [(x, 300, x + 200, 800) for x in (0, 500, 1000, 1500)]
        p = R.plan_shot(W, H, found(cross), [0.05, 0.55, 1.05, 1.55])
        self.assertEqual(p["mode"], "crop"); self.assertEqual(len(p["path"]), 5); self.assertLess(p["path"][0][1], p["path"][-1][1])   # it follows, it does not fall back to fit
        self.assertEqual(p["path"][0][0], 0.0)                                                              # carried back to the first instant of the shot
        self.assertEqual(R.extend([(0.5, 100, 0), (1.0, 200, 0)], 1.5, 1000, 0), [(0.0, 0, 0), (0.5, 100, 0), (1.0, 200, 0), (1.5, 300, 0)])
        self.assertEqual(R.plan_shot(W, H, found([(300, 200, 1300, 900)]), [0.05])["mode"], "fit")        # too wide in a single frame
        self.assertEqual(R.plan_shot(W, H, found(cross, force_fit=True), [0.05] * 4)["mode"], "fit")
        self.assertEqual(R.plan_shot(1080, 3000, found([(200, 100, 900, 2900)]), [0.05])["mode"], "pan")   # head to feet taller than the window
        self.assertEqual(R.plan_shot(W, H, dict(R.NOTHING), [])["mode"], "blur")

    def test_force_fit_shows_the_whole_window_over_the_blur(self):
        p = R.plan(W, H, (900, 300, 1100, 800), force_fit=True)
        self.assertEqual(p["mode"], "fit"); self.assertGreaterEqual(p["crop"][2], WW)


def obj(box, cls, conf=0.9): return {"box": box, "cls": cls, "conf": conf}


class Fake:
    """Detector stand-in: fixed people and objects for every frame."""
    def __init__(self, people=(), objects=()): self.p, self.o = list(people), list(objects)
    def people(self, image): return [{"box": b, "face": None} for b in self.p]
    def objects(self, image): return list(self.o)


class SubjectChain(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.flat = [Image.new("RGB", (640, 360), (120, 120, 120)) for _ in range(4)]

    PERSON = {"box": (90, 40, 210, 310), "face": (150, 70), "head": (130, 45, 170, 100), "torso": (100, 110, 200, 220), "hand_l": (60, 200, 80, 220),
              "hand_r": (215, 200, 235, 220), "body": (100, 110, 200, 300), "shoulders": 100, "conf": 0.95}

    def test_region_comes_from_keypoints_and_yolo_is_presence_only(self):
        det = Fake(objects=[obj((40, 20, 260, 340), R.PERSON)]); det.people = lambda image: [dict(self.PERSON)]
        f = R.find_subject(self.flat, 640, 360, det)                                 # the window here is 202 px wide: everything fits
        self.assertEqual(f["kind"], "person"); self.assertFalse(f["force_fit"]); self.assertEqual(f["hands_kept"], 2)
        self.assertEqual(f["keep"], (103, 45, 197, 220))                             # head and torso; shoulders may lose 3% a side
        self.assertEqual(f["subject"], (60, 45, 235, 300))                           # plus both hands and the legs; the YOLO box (40..260) is ignored
        self.assertEqual(len(f["frames"]), 4); self.assertEqual(f["frames"][0]["core"], (103, 45, 197, 220))

    def test_priority_head_then_torso_then_hands(self):
        p = self.PERSON
        core, need, kept = R.person_regions(p, 400, 400); self.assertEqual((core, kept), ((103, 45, 197, 220), 2)); self.assertEqual(need, (60, 45, 235, 300))
        core, need, kept = R.person_regions(p, 150, 400)                             # both hands need 175 px: one hand may crop
        self.assertEqual(kept, 1); self.assertLessEqual(need[2] - need[0], 150); self.assertTrue(R.contains(need, core))
        self.assertTrue(R.contains(need, p["hand_l"]) != R.contains(need, p["hand_r"]))   # exactly one hand is held
        core, need, kept = R.person_regions(p, 100, 400)                             # no hand fits: head and torso only
        self.assertEqual((kept, need[0], need[2]), (0, 103, 197))
        core, need, kept = R.person_regions(p, 80, 400); self.assertEqual(core, (103, 45, 197, 220))   # the core is never trimmed, even if it cannot fit

    def test_shoulder_tolerance_is_six_percent(self):
        core, need, kept = R.person_regions({"box": (0, 0, 100, 200), "head": (40, 0, 60, 20), "torso": (0, 30, 100, 120), "body": (0, 30, 100, 200), "shoulders": 100})
        self.assertEqual(core, (3, 0, 97, 120)); self.assertEqual(need, (3, 0, 97, 200)); self.assertAlmostEqual(R.SHOULDER_CROP, 0.06)
        self.assertEqual(R.person_regions({"box": (1, 2, 3, 4), "face": None}), ((1, 2, 3, 4), (1, 2, 3, 4), 2))   # no keypoints: keep the whole box

    def test_keypoints_drop_out_but_yolo_still_sees_the_person(self):
        class Drops(Fake):
            n = 0
            def people(self, image): Drops.n += 1; return [dict(SubjectChain.PERSON)] if Drops.n <= 2 else []
        f = R.find_subject(self.flat, 640, 360, Drops(objects=[obj((70, 30, 250, 340), R.PERSON)]))
        self.assertFalse(R.find_subject(self.flat, 640, 360, Fake(people=[(100, 50, 200, 300)]))["frames"][0]["estimated"])
        self.assertEqual(f["hits"], 2); self.assertFalse(f["force_fit"])            # still the same person, not a second one without keypoints
        self.assertEqual([x["estimated"] for x in f["frames"]], [False, False, True, True])
        est = f["frames"][3]["core"]; self.assertAlmostEqual((est[0] + est[2]) / 2, 160); self.assertEqual(est[1], 30)   # head and torso guessed from the top of the box

    def test_person_without_keypoints_is_shown_with_fit(self):
        f = R.find_subject(self.flat, 1280, 720, Fake(people=[(100, 50, 200, 300)], objects=[obj((400, 60, 500, 300), R.PERSON)]))
        self.assertEqual(f["kind"], "person"); self.assertTrue(f["force_fit"]); self.assertEqual(f["subject"], (200, 100, 1000, 600))   # both people, in source pixels
        only_yolo = R.find_subject(self.flat, 640, 360, Fake(objects=[obj((400, 60, 500, 300), R.PERSON)]))
        self.assertTrue(only_yolo["force_fit"]); self.assertEqual(R.plan(640, 360, only_yolo["subject"], force_fit=True)["mode"], "fit")

    def test_upside_down_pose_is_dropped(self):
        self.assertFalse(R.plausible({"box": (0, 0, 9, 9), "head": (100, 300, 140, 340), "body": (80, 50, 200, 280)}))   # head under the body
        self.assertTrue(R.plausible({"box": (0, 0, 9, 9), "head": (100, 20, 140, 60), "body": (80, 50, 200, 280)}))
        self.assertTrue(R.plausible({"box": (0, 0, 9, 9), "face": None}))

    def test_animals_before_objects(self):
        f = R.find_subject(self.flat, 640, 360, Fake(objects=[obj((10, 10, 100, 100), 39), obj((300, 100, 400, 200), 16, 0.5)]))
        self.assertEqual(f["kind"], "animal"); self.assertEqual(f["subject"], (300, 100, 400, 200))

    def test_objects_take_the_most_prominent_one(self):
        f = R.find_subject(self.flat, 640, 360, Fake(objects=[obj((10, 10, 40, 40), 39, 0.9), obj((300, 100, 420, 300), 39, 0.8), obj((560, 100, 630, 300), 39, 0.8)]))
        self.assertEqual(f["kind"], "object"); self.assertEqual(f["subject"], (300, 100, 420, 300)); self.assertFalse(f["force_fit"])   # one object: not the speck, and the central one of two equals

    def test_object_filling_the_frame_is_the_subject_shown_with_fit(self):
        f = R.find_subject(self.flat, 640, 360, Fake(objects=[obj((300, 100, 420, 300), 39, 0.8), obj((10, 10, 630, 350), 60, 0.9)]))
        self.assertEqual(f["subject"], (10, 10, 630, 350)); self.assertTrue(f["force_fit"])
        self.assertEqual(R.plan(640, 360, f["subject"], force_fit=f["force_fit"])["mode"], "fit")

    def test_one_confident_detection_is_enough(self):
        from PIL import Image
        class Once(Fake):
            def __init__(self, conf): super().__init__(); self.n = 0; self.conf = conf
            def objects(self, image): self.n += 1; return [obj((300, 100, 420, 300), 39, self.conf)] if self.n == 3 else []
        self.assertEqual(R.find_subject(self.flat, 640, 360, Once(0.9))["kind"], "object")     # seen once, clearly
        self.assertIsNone(R.find_subject(self.flat, 640, 360, Once(0.5))["subject"])           # seen once, faintly: a blip
        self.assertTrue(R.enough(1, 5, 0.95, 0.9)); self.assertFalse(R.enough(1, 5, 0.6, 0.9)); self.assertTrue(R.enough(2, 5)); self.assertFalse(R.enough(0, 1, 1.0, 0.5))

    def test_aim_point_leans_to_sharp_frames(self):
        from PIL import Image, ImageDraw, ImageFilter
        crisp = Image.new("RGB", (640, 360), (40, 40, 40)); d = ImageDraw.Draw(crisp)
        for x in range(0, 640, 8): d.line((x, 0, x, 360), fill=(230, 230, 230))
        soft = crisp.filter(ImageFilter.GaussianBlur(6))
        class Moves(Fake):
            def people(self, image): return [{"box": (100, 50, 200, 300) if R.sharpness(image) > 500 else (400, 50, 500, 300), "face": None}]
        f = R.find_subject([crisp, soft, soft], 640, 360, Moves())
        self.assertLess(f["centre"][0], (150 + 450 + 450) / 3)                                 # pulled toward where the subject is in the sharp frame
        self.assertGreater(R.sharpness(crisp), 10 * R.sharpness(soft))

    def test_saliency_then_nothing(self):
        from PIL import Image, ImageDraw
        blob = Image.new("RGB", (640, 360), (30, 30, 30)); ImageDraw.Draw(blob).ellipse((420, 120, 540, 240), fill=(240, 230, 200))
        f = R.find_subject([blob] * 3, 640, 360, Fake())
        self.assertEqual(f["kind"], "salient"); self.assertTrue(R.contains(f["subject"], (430, 130, 530, 230)))
        self.assertIsNone(R.find_subject(self.flat, 640, 360, Fake())["subject"])                       # an even frame: nothing
        speck = Image.new("RGB", (640, 360), (30, 30, 30)); ImageDraw.Draw(speck).ellipse((300, 20, 312, 32), fill=(255, 255, 255))
        self.assertIsNone(R.saliency_box([speck] * 3))                                                  # a glint is not a subject

    def test_one_frame_blip_is_ignored(self):
        self.assertTrue(R.enough(2, 5)); self.assertFalse(R.enough(1, 5)); self.assertTrue(R.enough(1, 1)); self.assertFalse(R.enough(0, 1))


def lavfi(path, src, extra=()):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", src, *extra, "-pix_fmt", "yuv420p", path], check=True)


class MediaModes(unittest.TestCase):
    def setUp(self): self.tmp = tempfile.mkdtemp()
    def tearDown(self): shutil.rmtree(self.tmp)

    def test_nothing_found_is_blur_over_a_static_fill_no_bars(self):
        src = f"{self.tmp}/flat.mp4"; out = f"{self.tmp}/o.mp4"
        lavfi(src, "color=c=0x708090:s=640x360:r=25:d=2", ["-vf", "noise=alls=12:allf=t"])
        r = R.reframe(src, out, 2.0, Fake())
        self.assertEqual(r["mode"], "blur"); self.assertEqual(info(out), (480, 854, "25/1")); self.assertFalse(R.black_bars(out, 1.0))

    def test_fit_backdrop_is_one_held_frame(self):
        src = f"{self.tmp}/move.mp4"; out = f"{self.tmp}/o.mp4"
        lavfi(src, "testsrc2=s=1280x720:r=30:d=2")                         # everything in this picture moves
        r = R.reframe(src, out, 2.0, Fake(people=[(100, 100, 560, 300)]))  # a wide subject: fit
        self.assertEqual(r["mode"], "fit"); self.assertEqual(info(out), (480, 854, "30/1"))
        a, b = frame_at(out, 0.2).crop((30, 14, 450, 80)), frame_at(out, 1.7).crop((30, 14, 450, 80))      # backdrop strip above the sharp layer
        diff = sum(abs(x - y) for x, y in zip(a.tobytes(), b.tobytes())) / (420 * 66 * 3)
        self.assertLess(diff, 2.0); self.assertFalse(R.black_bars(out, 1.0))

    def test_tall_subject_pans_and_keeps_fps(self):
        src = f"{self.tmp}/tall.mp4"; out = f"{self.tmp}/o.mp4"
        lavfi(src, "testsrc2=s=540x1400:r=24:d=2")
        r = R.reframe(src, out, 2.0, Fake(people=[(128, 28, 512, 1630)]))   # in the 640-wide sampled frame: fills it top to bottom
        self.assertEqual(r["mode"], "pan"); self.assertEqual(info(out), (1080, 1920, "24/1")); self.assertFalse(R.black_bars(out, 1.0))
        self.assertEqual((r["resamples"], r["encodes"]), (1, 1))

    def test_tall_subject_moving_sideways_pans_with_fixed_x(self):
        src = f"{self.tmp}/tall.mp4"; out = f"{self.tmp}/o.mp4"
        lavfi(src, "testsrc2=s=540x1400:r=24:d=2")

        class Drifts(Fake):                                                 # a tall person whose box slides to the right frame by frame
            n = 0
            def people(self, image): Drifts.n += 1; x = 40 + 60 * Drifts.n; return [{"box": (x, 28, x + 200, 1630), "face": None}]
        r = R.reframe(src, out, 2.0, Drifts()); shot = r["shots"][0]
        self.assertEqual(r["mode"], "pan"); self.assertEqual(info(out), (1080, 1920, "24/1")); self.assertFalse(R.black_bars(out, 1.0)); self.assertEqual((r["resamples"], r["encodes"]), (1, 1))
        self.assertNotIn("x_path", shot); self.assertEqual(shot["crop"][0], 0); self.assertEqual(shot["crop"][2], 540)   # the window is the frame's whole width: nothing to follow sideways
        self.assertTrue(r["subject_visible"])

    def test_subject_crossing_left_to_right_never_leaves_the_window(self):
        import numpy as np
        src = f"{self.tmp}/cross.mp4"; out = f"{self.tmp}/o.mp4"                # a red figure crosses a 1080p frame in 3 seconds
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x303840:s=1920x1080:r=30:d=3", "-f", "lavfi", "-i", "color=c=red:s=160x500:r=30:d=3",
                        "-filter_complex", "[0:v][1:v]overlay=x='40+560*t':y=300", "-pix_fmt", "yuv420p", src], check=True)

        def red_box(image):
            a = np.asarray(image.convert("RGB")).astype(int); m = (a[:, :, 0] > 150) & (a[:, :, 1] < 90) & (a[:, :, 2] < 90)
            ys, xs = np.where(m)
            return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None

        class Sees(Fake):
            def people(self, image): b = red_box(image); return [{"box": b, "face": None}] if b else []
        r = R.reframe(src, out, 3.0, Sees()); shot = r["shots"][0]
        self.assertEqual((r["mode"], r["resamples"]), ("crop", 1)); self.assertTrue(shot["tracked"]); self.assertTrue(r["subject_visible"])
        self.assertGreater(shot["path"][-1][1] - shot["path"][0][1], 800)       # the window travelled with it
        self.assertEqual(info(out), (1080, 1920, "30/1"))
        with tempfile.TemporaryDirectory() as d:                                # every output frame: the whole figure is in view, off both edges
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-vf", "scale=270:480", f"{d}/f%03d.png"], check=True)
            frames = sorted(os.listdir(d)); self.assertGreaterEqual(len(frames), 88)
            from PIL import Image
            for f in frames:
                b = red_box(Image.open(os.path.join(d, f))); self.assertIsNotNone(b, f)
                self.assertAlmostEqual(b[2] - b[0], 160 * 270 / 607.5, delta=3, msg=f)   # full width of the figure: nothing cut off
                self.assertTrue(b[0] >= 1 and b[2] <= 269, f"{f}: {b}")

    def test_real_record_with_the_saliency_fallback_serialises(self):
        import json
        from engine import pipeline
        src = f"{self.tmp}/blob.mp4"; out = f"{self.tmp}/o.mp4"            # nothing to detect, but a bright shape stands out
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x202020:s=640x360:r=25:d=1.2", "-f", "lavfi", "-i", "color=c=white:s=150x150:r=25:d=1.2",
                        "-filter_complex", "[0:v][1:v]overlay=x=380:y=100", "-pix_fmt", "yuv420p", src], check=True)
        r = R.reframe(src, out, 1.2, Fake())
        self.assertEqual(r["found"], "salient")
        text = json.dumps(r)                                                # plain json, no fallback handler: this is what crashed the live run
        self.assertEqual(json.loads(text)["shots"][0]["found"], "salient")

        def walk(o):
            if isinstance(o, dict): [walk(v) for v in o.values()]
            elif isinstance(o, list): [walk(v) for v in o]
            else: self.assertIn(type(o), (bool, int, float, str, type(None)), repr(o))
        walk(r)                                                             # every value is a native Python type, not a numpy one
        old = (pipeline.RUNS, pipeline.WORK); pipeline.RUNS, pipeline.WORK = f"{self.tmp}/runs", f"{self.tmp}/work"
        try:                                                                # and it goes through the run record the way a render does
            run = pipeline.Run("run-970", create=True)
            pipeline.save_retrieval(run, {}, {"0": {"target": "t", "weak": False, "chosen": "x", "score": 0.3, "threshold": 0.2, "candidates": [{"id": "x", "reframe": r}]}})
            self.assertEqual(json.load(open(run.path))["retrieval"]["0"]["candidates"][0]["reframe"]["found"], "salient")
        finally: pipeline.RUNS, pipeline.WORK = old

    def test_native_converts_numpy_scalars(self):
        import numpy as np
        got = R.native({"a": np.bool_(True), "b": [np.float64(1.5), (np.int64(2), "s")], 3: None})
        self.assertEqual(got, {"a": True, "b": [1.5, [2, "s"]], "3": None}); self.assertIs(type(got["a"]), bool); self.assertIs(type(got["b"][0]), float)

    def test_weak_detection_is_flagged_and_logged(self):
        src = f"{self.tmp}/flat.mp4"; out = f"{self.tmp}/o.mp4"; said = []
        lavfi(src, "color=c=0x708090:s=640x360:r=25:d=3", ["-vf", "noise=alls=12:allf=t"])

        class Sometimes(Fake):                                              # a confident object, but only in 2 of the 6 sampled frames
            n = 0
            def objects(self, image): Sometimes.n += 1; return [obj((300, 100, 420, 300), 39, 0.9)] if Sometimes.n in (2, 3) else []
        r = R.reframe(src, out, 3.0, Sometimes(), log=said.append)
        self.assertTrue(r["weak_detection"]); self.assertTrue(r["shots"][0]["weak_detection"]); self.assertEqual(r["shots"][0]["frames_with_subject"], 2)
        self.assertTrue(any("weak detection" in m and "2 of 7" in m for m in said), said)
        steady = R.reframe(src, out, 3.0, Fake(objects=[obj((300, 100, 420, 300), 39, 0.9)]), log=said.append)
        self.assertFalse(steady["weak_detection"])

    def test_a_later_start_needs_no_extra_encode(self):
        src = f"{self.tmp}/move.mp4"; out = f"{self.tmp}/o.mp4"
        lavfi(src, "testsrc2=s=1920x1080:r=30:d=3")
        r = R.reframe(src, out, 1.5, Fake(people=[(250, 100, 380, 330)]), start=1.0, loop=True)
        self.assertEqual((r["mode"], r["encodes"], r["resamples"]), ("crop", 1, 1)); self.assertEqual(info(out), (1080, 1920, "30/1"))
        self.assertAlmostEqual(R.video_info(out)[3], 1.5, delta=0.1)
        short = R.reframe(src, out, 4.0, Fake(people=[(250, 100, 380, 330)]), start=1.0, loop=True)   # asks for more than is left: loops first
        self.assertEqual(short["encodes"], 2); self.assertAlmostEqual(R.video_info(out)[3], 4.0, delta=0.1)

    def test_each_shot_is_reframed_on_its_own(self):
        src = f"{self.tmp}/cut.mp4"; out = f"{self.tmp}/o.mp4"             # a person on the left, hard cut, a person on the right
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", FIX[18], "-i", FIX[12], "-filter_complex",
                        "[0:v]fps=12,trim=0:1.5,setpts=PTS-STARTPTS[a];[1:v]fps=12,trim=0:1.5,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1", "-pix_fmt", "yuv420p", src], check=True)

        class BySide:                                                       # stands in for the detectors: finds the person where the fixture has one
            def people(self, image):
                dark = sum(image.convert("L").resize((16, 9)).tobytes()) / 144 < 120   # the warehouse shot is darker than the white room
                return [{"box": (120, 70, 215, 320) if dark else (320, 20, 450, 320), "face": None}]
            def objects(self, image): return []
        r = R.reframe(src, out, 3.0, BySide())
        self.assertEqual(len(r["shots"]), 2); self.assertAlmostEqual(r["shots"][0]["end"], 1.5, delta=0.15)
        self.assertNotEqual(r["shots"][0]["crop"][0], r["shots"][1]["crop"][0])   # a different window for each shot
        self.assertTrue(all(s["subject_visible"] for s in r["shots"]))
        self.assertEqual(info(out), (480, 854, "12/1")); self.assertAlmostEqual(R.video_info(out)[3], 3.0, delta=0.2)
        self.assertEqual(len(R.detect_cuts(src)), 1)


def detectors_or_none():
    d = R.Detectors()
    if d.pose is None or d.yolo is None: print("people/object detectors not available here"); return None
    return d


class RealClips(unittest.TestCase):
    """The detectors on real footage: the 20 landscape clips from before, and the adversarial set."""
    @classmethod
    def setUpClass(cls):
        cls.det = detectors_or_none(); cls.tmp = tempfile.mkdtemp(); cls.res = {}
        if cls.det is None: return
        for f in FIX + ADV:
            out = os.path.join(cls.tmp, os.path.basename(os.path.dirname(f)) + "-" + os.path.basename(f)); d = R.video_info(f)[3]
            cls.res[f] = (out, d, R.reframe(f, out, d, cls.det, log=lambda m: None))
        cls.det.close()

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp)

    def setUp(self):
        if self.det is None: self.skipTest("mediapipe or the YOLO weights are not available")

    def test_landscape_set_at_least_16_of_20_are_crops_with_heads_and_hands_intact(self):
        self.assertEqual(len(FIX), 20)
        r = [self.res[f][2] for f in FIX]
        crop = [x["mode"] == "crop" and x["keep_visible"] and x["found"] == "person" for x in r]
        self.assertGreaterEqual(sum(crop), 16, [os.path.basename(f) for f, k in zip(FIX, crop) if not k])
        self.assertTrue(all(x["keep_visible"] for x in r))                  # heads and hands are in view in every clip, whatever the mode

    def test_adversarial_set(self):
        hard = [f for f in ADV if os.path.basename(f)[:2] in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10")]; empty = [f for f in ADV if "empty-frame" in f]
        self.assertEqual(len(hard), 10); self.assertEqual(len(empty), 1)
        ok = [self.res[f][2]["subject_visible"] for f in hard]
        self.assertGreaterEqual(sum(ok), 8, [os.path.basename(f) for f, k in zip(hard, ok) if not k])
        for f in hard:                                                      # never the last resort when something is there
            self.assertTrue(all(s["mode"] in ("crop", "fit", "pan") for s in self.res[f][2]["shots"]), os.path.basename(f))
        self.assertEqual(self.res[empty[0]][2]["mode"], "blur")             # only the empty frame falls back to blur
        kinds = {os.path.basename(f)[3:-4]: self.res[f][2]["found"] for f in hard}
        self.assertEqual(kinds["animal"], "animal"); self.assertEqual(kinds["product"], "object"); self.assertEqual(kinds["back-to-camera"], "person")

    def test_1080p_landscape_gives_1080x1920_in_one_resample_heads_and_hands_intact(self):
        f = next(f for f in ADV if "landscape-1080p" in f); out, d, r = self.res[f]
        self.assertEqual(R.video_info(f)[:2], (1920, 1080)); self.assertEqual(info(out)[:2], (1080, 1920))
        self.assertEqual((r["mode"], r["found"]), ("crop", "person")); self.assertEqual((r["resamples"], r["encodes"]), (1, 1))
        self.assertTrue(r["keep_visible"]); self.assertEqual(r["shots"][0]["crop"][2:], [608, 1080])   # the 607.5 x 1080 window, not a smaller one

    def test_low_angle_single_subject_is_cropped_with_head_and_torso_intact(self):
        r = next(self.res[f][2] for f in ADV if "low-angle" in f); shot = r["shots"][0]
        self.assertEqual((r["mode"], r["found"]), ("crop", "person")); self.assertTrue(r["keep_visible"])   # head and torso inside the window at every sample
        self.assertTrue(shot["tracked"]); self.assertGreaterEqual(len(shot["path"]), shot["frames"])

    def test_weak_detection_flag_on_real_clips(self):
        flag = {os.path.basename(f)[3:-4]: self.res[f][2]["weak_detection"] for f in ADV}
        self.assertTrue(flag["motion-blur"]); self.assertFalse(flag["back-to-camera"]); self.assertFalse(flag["animal"]); self.assertFalse(flag["empty-frame"])

    def test_standing_full_body_pans_over_the_whole_person(self):
        f = next(f for f in ADV if "standing-full-body" in f); self.assertEqual(R.video_info(f)[0], 1080)   # a 1080-wide tall strip
        self.assertEqual(info(self.res[f][0])[:2], (1080, 1920))
        r = next(self.res[f][2] for f in ADV if "standing-full-body" in f); shot = r["shots"][0]
        self.assertEqual(r["mode"], "pan"); self.assertNotEqual(shot["y_end"], shot["crop"][1])   # it really moves
        self.assertTrue(r["keep_visible"]); self.assertTrue(r["subject_visible"])

    def test_vertical_source_is_the_whole_frame(self):
        f = next(f for f in ADV if "vertical-1080x1920" in f); out, d, r = self.res[f]
        self.assertEqual(R.video_info(f)[:2], (1080, 1920)); self.assertEqual(info(out)[:2], (1080, 1920))
        self.assertEqual(len(r["shots"]), 1)                                                   # one clean shot of the woman
        self.assertEqual(r["mode"], "crop"); self.assertEqual(r["crop"], [0, 0, 1080, 1920])   # already 9:16: the largest window is the frame, so no offset and no pan
        self.assertNotIn("y_end", r["shots"][0]); self.assertNotIn("x_end", r["shots"][0]); self.assertEqual(r["found"], "person")
        self.assertEqual((r["resamples"], r["encodes"]), (1, 1)); self.assertEqual(info(out)[2], info(f)[2])
        self.assertTrue(r["keep_visible"]); self.assertTrue(r["subject_visible"])

    def test_two_shot_pans_sideways_only_when_asked(self):
        f = next(f for f in ADV if "09-two-shot" in f); d = R.video_info(f)[3]; fps = info(f)[2]
        self.assertEqual(self.res[f][2]["mode"], "fit")                                        # the default is unchanged
        det = detectors_or_none()
        if det is None: self.skipTest("mediapipe or the YOLO weights are not available")
        try: out = os.path.join(self.tmp, "two-shot-pan.mp4"); r = R.reframe(f, out, d, det, log=lambda m: None, wide="pan")
        finally: det.close()
        self.assertEqual(r["mode"], "pan"); self.assertIn("x_end", r["shots"][0]); self.assertEqual((r["resamples"], r["encodes"]), (1, 1))
        self.assertEqual(info(out)[2], fps); self.assertEqual(info(out)[:2], tuple(r["out"]))
        for t in (0.1, d / 2, max(0.1, d - 0.25)): self.assertFalse(R.black_bars(out, t), f"at {t:.1f}")

    def test_product_clip_frames_the_hero_object(self):
        r = next(self.res[f][2] for f in ADV if "product" in f); x0, _, x1, _ = r["subject"]; w = r["source"][0]
        self.assertEqual((r["mode"], r["found"]), ("crop", "object")); self.assertTrue(r["subject_visible"])
        self.assertLess(x1 - x0, 0.25 * w)                                  # one bottle, not the row of them
        self.assertLess(abs((x0 + x1) / 2 - w / 2), 0.15 * w)               # the one in the middle of the frame

    def test_no_black_bars_size_and_fps_anywhere(self):
        for f, (out, d, r) in self.res.items():
            self.assertEqual(info(out)[:2], tuple(r["out"]), f); self.assertIn(info(out)[0], (480, 1080)); self.assertEqual(info(out)[2], info(f)[2], f)
            self.assertEqual(r["resamples"], 1, f)
            for t in (0.1, d / 2, max(0.1, d - 0.25)): self.assertFalse(R.black_bars(out, t), f"{os.path.basename(f)} at {t:.1f}")


if __name__ == "__main__":
    unittest.main()
