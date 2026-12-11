"""The cut-clip vision check looks at the part of the clip the reel actually shows (from the cut's first frame, for the scene's length), not at the whole cut.
Beat jobs sample the expected shown span, assembly checks again when the real scene length differs by more than 0.3 s. No network; a stand-in vision keyed on frame colour
(green = no subject, red = the subject)."""
import io, json, os, re, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import Image  # noqa: E402
from engine import beats, confirm as CF, providers, watermark as WM  # noqa: E402
from tests.test_beats import FakeFootage, SCENES  # noqa: E402
from tests.test_retrieval import ColourEmbedder  # noqa: E402

TARGET, SUBJECT = "red thing", "thing"


def make_split(path, green=1.5, red=2.5):
    """A clip that starts without the subject (green) and has it later (red)."""
    d = os.path.dirname(path); parts = []
    for name, rgb, s in (("g", "0x00c800", green), ("r", "0xdc1e1e", red)):
        p = os.path.join(d, f"{os.path.basename(path)}.{name}.mp4"); parts.append(p)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={rgb}:s=160x284:r=15:d={s}", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", p], check=True)
    lst = path + ".txt"
    with open(lst, "w") as fh: fh.write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", path], check=True)


class ColourVision:
    """look(): a frame that is mostly red shows 'red thing', any other frame shows 'empty grass'. judge(): clearly visible when that frame's line lists 'red thing'."""
    def __init__(self): self.looks, self.judges = [], []; self.last = {"look": "fake", "judge": "fake"}
    def available(self): return True
    def look(self, prompt, images):
        self.looks.append(len(images)); things = []
        for b in images:
            r, g, _ = Image.open(io.BytesIO(b)).convert("RGB").resize((1, 1)).getpixel((0, 0)); things.append("red thing" if r > g else "empty grass")
        return json.dumps({"frames": [{"things": [t], "seen": t, "watermark": None} for t in things], "watermark_present": False, "watermark_confidence": 0.0, "watermark_what": ""})
    def judge(self, prompt):
        self.judges.append(prompt); lines = re.findall(r"^frame \d+: .*$", prompt, re.M)
        return json.dumps({"frames": [{"subject_visible": "clearly" if "red thing" in x else "no", "score": 0.9 if "red thing" in x else 0.1} for x in lines]})


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(); cls.src = os.path.join(cls.tmp, "split.mp4"); make_split(cls.src)
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp)
    def setUp(self): self._w = CF.RETRY_WAIT; CF.RETRY_WAIT = 0
    def tearDown(self): CF.RETRY_WAIT = self._w

    def provider(self):
        p = providers.get("footage", {"provider": "stock", "candidates": 12}, None)
        cat = [{"id": "fx:split", "source": "Fixture", "title": "split", "author": "t", "license": "CC0", "url": "file://" + self.src, "fetch": "file://" + self.src}]
        p.s_wikimedia = lambda q, n: [dict(c) for c in cat][:n]; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
        p.cut = lambda c, need, out: shutil.copy(self.src, out) is not None   # the "cut" is the whole fixture, from its first frame
        return p

    def emb(self):
        class Emb(ColourEmbedder):
            def images(self, frames): return [[100.0, -50.0, -50.0]] * len(frames)   # every clip scores like red: the CLIP gate passes, the vision check decides
        return Emb()

    def find(self, name, L, text="x", vis=None, runner=None):
        p = self.provider(); work = os.path.join(self.tmp, name); os.makedirs(work); vis = vis or ColourVision()
        sc = [{"text": text, "target": TARGET, "subject": SUBJECT}]
        if runner: runner(p, sc, work, vis)
        else: p.find(sc, [L], work, log=lambda m: None, threshold=0.5, embedder=self.emb(), vision=vis)
        rec = p.retrieval["0"]; return rec, next((c for c in rec["candidates"] if c.get("vision")), None), vis


class SampledSpan(Base):
    def test_sample_takes_frames_from_the_span_and_wraps_past_the_end(self):
        def reds(**kw): return [f.getpixel((5, 5))[0] > f.getpixel((5, 5))[1] for f in WM.sample(self.src, **kw)]
        self.assertEqual(reds(), [False, True, True])                    # the whole file (4 s): 0.4, 2.0, 3.6
        self.assertEqual(reds(span=1.2), [False, False, False])           # 0.12, 0.6, 1.08: all before the red part
        self.assertEqual(reds(span=3.5), [False, True, True])             # 0.35, 1.75, 3.15 (red from 1.5 s)
        self.assertEqual(reds(span=8.0), [False, True, True])             # 0.8, 4.0 -> 0.0, 7.2 -> 3.2: past the end the clip loops, as the reel plays it
        self.assertEqual(len(WM.sample(self.src, span=2.0, start=1.0)), 3)

    def test_check_clip_on_the_shown_span(self):
        v = ColourVision(); r = CF.check_clip(v, WM.sample(self.src, span=1.2), TARGET, SUBJECT); self.assertEqual((r["action"], r["ok_frames"]), ("reject", 0))
        r = CF.check_clip(v, WM.sample(self.src, span=3.5), TARGET, SUBJECT); self.assertEqual((r["action"], r["ok_frames"]), ("ok", 2))


class SerialPath(Base):
    def test_short_scene_without_the_subject_in_its_shown_part_is_rejected(self):
        rec, c, vis = self.find("short", 1.2)
        self.assertIsNone(rec["chosen"]); self.assertEqual(c["rejected"], "not confirmed after cut"); self.assertEqual(c["vision"]["ok_frames"], 0)
        self.assertEqual(c["vision"]["span"], [0.0, 1.2])      # the cut is 1.8 s; only the first 1.2 s are shown, and that is what was checked

    def test_longer_scene_with_two_of_three_shown_frames_keeps_the_clip(self):
        rec, c, vis = self.find("long", 3.5)
        self.assertEqual(rec["chosen"], "fx:split"); self.assertEqual((c["vision"]["action"], c["vision"]["ok_frames"], c["vision"]["span"]), ("ok", 2, [0.0, 3.5]))


class BeatJob(Base):
    def run_job(self, name, text, dur):
        def runner(p, sc, work, vis): beats.run_beat(p, sc, 0, work, dur, threshold=0.5, embedder=self.emb(), vision=vis)
        return self.find(name, None, text=text, runner=runner)

    def test_expected_spoken_length(self):
        self.assertAlmostEqual(beats.est_spoken("one two three four five six"), 6 / 2.6 + 0.35)

    def test_check_uses_the_expected_spoken_span_not_the_whole_cut(self):
        # 6 words: spoken ~2.66 s; cut 3.5 s. Frames at 10/50/90% of 2.66 s = 0.27, 1.33, 2.39: one red of three -> rejected (the whole cut would have shown 2 red)
        rec, c, _ = self.run_job("job-short", "one two three four five six", 2.9)
        self.assertIsNone(rec["chosen"]); self.assertEqual((c["vision"]["span"], c["vision"]["ok_frames"]), ([0.0, 2.66], 1))
        # 12 words: spoken ~4.97 s, longer than the 3.5 s cut: span = the cut. Frames 0.35, 1.75, 3.15: two red -> kept
        rec, c, _ = self.run_job("job-long", " ".join(["w"] * 12), 2.9)
        self.assertEqual(rec["chosen"], "fx:split"); self.assertEqual(c["vision"]["span"], [0.0, 3.5])


def put(work, n, cid, span, clip):
    d = os.path.join(work, "beats", f"{n:02d}"); os.makedirs(d, exist_ok=True); shutil.copy(clip, f"{d}/clip.mp4")
    rec = {"target": SCENES[n]["target"], "query": "q", "retry_query": None, "threshold": 0.3, "model": "m", "chosen": cid, "score": 0.5, "best_score": 0.5, "weak": False,
           "candidates": [{"id": cid, "score": 0.5, "vision": {"action": "ok", "span": span, "ok_frames": 3}}]}
    json.dump({"model": "m", "beats": {str(n): {"target": "t", "query": "q", "candidates": [{"id": cid}]}}}, open(f"{d}/pool.json", "w"))
    json.dump({"scene": n, "source": "Job", "title": cid, "author": "", "license": "", "url": f"u-{cid}"}, open(f"{d}/credit.json", "w")); json.dump([], open(f"{d}/log.json", "w"))
    json.dump(rec, open(f"{d}/record.json", "w"))


class Assembly(Base):
    class Footage(FakeFootage):
        def find(self, scenes, durs, folder, **k):
            self.deadlines = getattr(self, "deadlines", []) + [k.get("deadline")]; self.shown_seen = getattr(self, "shown_seen", []) + [dict(getattr(self, "shown", {}))]
            return super().find(scenes, durs, folder, **k)

    def merge(self, durs, spans):
        work = tempfile.mkdtemp(dir=self.tmp)
        for n, (cid, span) in enumerate(zip("abc", spans)): put(work, n, cid, span, self.src)
        vis = ColourVision(); logs = []; ff = self.Footage(picks={1: "z"})
        credits, ret, pool = beats.merge(None, [dict(s) for s in SCENES], durs, work, ff, log=logs.append, load_embedder=lambda: (ColourEmbedder(), 0.3), vision=vis)
        return ret, ff, vis, logs

    def test_recheck_only_when_the_real_length_differs_by_more_than_0_3_s(self):
        ret, ff, vis, logs = self.merge([3.7, 3.7, 3.7], [[0, 3.5], [0, 3.4], [0, 3.0]])     # differences 0.2, 0.3, 0.7
        self.assertEqual((len(vis.looks), len(vis.judges)), (1, 1)); self.assertEqual(ff.calls, [])
        self.assertNotIn("vision_shown", ret["0"]["candidates"][0]); self.assertNotIn("vision_shown", ret["1"]["candidates"][0])   # 0.3 is not "more than 0.3"
        vs = ret["2"]["candidates"][0]["vision_shown"]; self.assertEqual((vs["action"], vs["span"]), ("ok", [0.0, 3.7]))
        self.assertEqual(ret["2"]["candidates"][0]["vision"]["span"], [0, 3.0])               # the job's own check stays on the candidate

    def test_reject_on_the_shown_part_runs_the_beat_again_without_the_clip(self):
        ret, ff, vis, logs = self.merge([3.5, 1.2, 3.5], [[0, 3.5], [0, 3.5], [0, 3.5]])
        self.assertEqual((len(vis.looks), len(vis.judges)), (1, 1))                           # only beat 1 differs (2.3 s)
        self.assertEqual([(c["beat"], c["dur"], sorted(c["exclude"])) for c in ff.calls], [(1, 1.2, ["a", "b", "c"])])
        self.assertEqual(ff.shown_seen[0], {1: 1.2})                                           # the re-run checks the real shown length
        self.assertTrue(ff.deadlines[0] is not None)
        self.assertEqual(ret["1"]["chosen"], "z"); self.assertEqual([ret[k]["chosen"] for k in ret], ["a", "z", "c"])
        rej = ret["1"]["assembly_rejects"][0]; self.assertEqual((rej["id"], rej["vision_shown"]["action"], rej["vision_shown"]["span"]), ("b", "reject", [0.0, 1.2]))
        self.assertTrue(any("Shot 2" in m and "rejected" in m for m in logs), logs); self.assertTrue(any("running it again" in m and "did not pass the check" in m for m in logs), logs)

    def test_clips_without_a_stored_span_are_left_alone(self):
        work = tempfile.mkdtemp(dir=self.tmp)
        for n, cid in enumerate("abc"): put(work, n, cid, None, self.src)
        vis = ColourVision(); beats.merge(None, [dict(s) for s in SCENES], [1.0, 1.0, 1.0], work, self.Footage(), log=lambda m: None, load_embedder=lambda: (ColourEmbedder(), 0.3), vision=vis)
        self.assertEqual(vis.looks, [])


if __name__ == "__main__":
    unittest.main()
