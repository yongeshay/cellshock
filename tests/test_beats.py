"""One job per beat: the plan, one beat on its own, putting the beats back together (merge), the render's use of them, and the workflow file. No network.
Run: python -m unittest discover -s tests"""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml  # noqa: E402
from engine import beats, confirm as CF, pipeline, providers, retrieval as R, vision as V  # noqa: E402
from tests.test_cut_vision import FakeVision  # noqa: E402
from tests.test_retrieval import COLOURS, ColourEmbedder, make_clip  # noqa: E402

SCENES = [{"text": "Line one.", "target": "yellow liquid swirling in a glass", "subject": "liquid", "shot": {"query": "yellow liquid"}},
          {"text": "Line two has a few more words in it than the first one does, so it runs longer.", "target": "green liquid in a glass", "subject": "liquid", "shot": {"query": "green liquid"}},
          {"text": "Line three.", "target": "blue liquid in a glass", "subject": "liquid", "shot": {"query": "blue liquid"}}]
HOOKS = [{"id": "A", "text": "A brand new hook for the first line."}]


def make_run(tmp, settings=None, scenes=SCENES, fmt="footage"):
    pipeline.RUNS, pipeline.WORK = os.path.join(tmp, "runs"), os.path.join(tmp, "work"); shutil.rmtree(pipeline.RUNS, ignore_errors=True)
    run = pipeline.Run("run-970", create=True, settings=settings if settings is not None else {"footage": {"provider": "stock", "sources": "wikimedia", "science_sources": "wikimedia"}})
    run.stage("script", "done", {"format": fmt, "scenes": [dict(s) for s in scenes], "hooks": HOOKS, "seconds": 30}); return run


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.old = (pipeline.RUNS, pipeline.WORK); self.addCleanup(self.cleanup)
    def cleanup(self):
        pipeline.RUNS, pipeline.WORK = self.old; shutil.rmtree(self.tmp)


class Plan(Base):
    def test_beat_list_for_a_stock_footage_run(self):
        make_run(self.tmp)
        self.assertEqual(beats.plan("run-970", "render", {}), [0, 1, 2]); self.assertEqual(beats.plan("run-970", "approve", {"choice": "A"}), [0, 1, 2])

    def test_empty_for_everything_else(self):
        make_run(self.tmp)
        self.assertEqual(beats.plan("run-970", "research", {}), []); self.assertEqual(beats.plan("run-970", "poll", {}), []); self.assertEqual(beats.plan("", "check", {}), [])
        self.assertEqual(beats.plan("run-970", "approve", {"park": True}), [])                                 # parking an approval renders nothing
        self.assertEqual(beats.plan("run-970", "render", {"settings": {"footage": {"provider": "none"}}}), [])  # this render swaps the provider
        self.assertEqual(beats.plan("run-971", "render", {}), [])                                               # no such run: the stage job reports that
        make_run(self.tmp, settings={"footage": {"provider": "grabber"}}); self.assertEqual(beats.plan("run-970", "render", {}), [])
        make_run(self.tmp, settings={}); self.assertEqual(beats.plan("run-970", "render", {}), [])             # studio.yaml default: footage none
        make_run(self.tmp, scenes=[{"text": "No shot here."}], fmt="infographic"); self.assertEqual(beats.plan("run-970", "render", {}), [])

    def test_command_prints_json_only_and_never_fails(self):
        make_run(self.tmp); out = io.StringIO()
        with contextlib.redirect_stdout(out): beats.main(["plan", "--run", "run-970", "--stage", "render", "--params", "{}"])
        self.assertEqual(json.loads(out.getvalue()), [0, 1, 2])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()): beats.main(["plan", "--run", "run-970", "--stage", "approve", "--params", '{"edits": {"9": "x"}}'])
        self.assertEqual(json.loads(out.getvalue()), [])                                                        # an approval that cannot be applied: no fan-out, the stage reports it

    def test_approval_edits_are_applied_in_memory_only(self):
        run = make_run(self.tmp); before = open(run.path).read()
        sc = beats.scenes_for(run, "approve", {"choice": "A", "edits": {"2": "Edited third line."}})
        self.assertEqual((sc[0]["text"], sc[2]["text"]), (HOOKS[0]["text"], "Edited third line.")); self.assertEqual(open(run.path).read(), before)
        self.assertEqual(beats.scenes_for(run, "render", {})[0]["text"], "Line one.")

    def test_plan_needs_only_pyyaml(self):
        """The plan job installs pyyaml and nothing else: importing and planning must not need numpy, PIL or torch."""
        make_run(self.tmp)
        code = ("import sys\nfor m in ('numpy','PIL','torch','soundfile','open_clip','transformers'): sys.modules[m] = None\n"
                "from engine import pipeline, beats\n"
                f"pipeline.RUNS = {os.path.join(self.tmp, 'runs')!r}; pipeline.WORK = {os.path.join(self.tmp, 'work')!r}\n"
                "print(beats.plan('run-970', 'render', {}))\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT); self.assertEqual(r.stdout.strip(), "[0, 1, 2]", r.stderr[-400:])

    def test_cut_length_estimate(self):
        self.assertEqual(beats.est_cut("Short."), 3.5); self.assertAlmostEqual(beats.est_cut(" ".join(["w"] * 13)), 13 / 2.6 + 1.5); self.assertEqual(beats.est_cut(""), 3.5)


class OneBeat(Base):
    """beats.cmd_run on a fixture library: the colour stand-in for CLIP, a stand-in vision model and a fake source."""
    @classmethod
    def setUpClass(cls):
        cls.lib = tempfile.mkdtemp(); cls.catalogue = []
        for n in ("yellow", "green", "blue"):
            for k, bump in enumerate((0, 15)):
                p = os.path.join(cls.lib, f"{n}-{k}.mp4"); make_clip(p, tuple(min(255, v + bump) for v in COLOURS[n]), seconds=3.0)
                cls.catalogue.append({"id": f"fx:{n}-{k}", "source": "Fixture", "title": f"{n} {k}", "author": "t", "license": "CC0", "url": "file://" + p, "fetch": "file://" + p})
        p = os.path.join(cls.lib, "dull.mp4"); make_clip(p, (120, 124, 128), noise=3)
        cls.catalogue.append({"id": "fx:dull", "source": "Fixture", "title": "dull", "author": "t", "license": "CC0", "url": "file://" + p, "fetch": "file://" + p})

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.lib)

    def go(self, n, run_scenes=SCENES):
        providers.load_all(); run = make_run(self.tmp, scenes=run_scenes); fv = FakeVision()
        def fake_source(inst, q, k): return [dict(c) for c in self.catalogue if any(w in c["title"].split() for w in q.split())][:k]
        with mock.patch.object(providers.REGISTRY["footage"]["stock"], "s_wikimedia", fake_source), mock.patch.object(R, "ClipEmbedder", ColourEmbedder), \
             mock.patch.object(R, "threshold_for", lambda profile, model: 0.5), mock.patch.object(V, "Vision", lambda *a, **k: fv), mock.patch.object(CF, "RETRY_WAIT", 0), \
             contextlib.redirect_stdout(io.StringIO()):
            beats.cmd_run("run-970", n, "render", {})
        return os.path.join(pipeline.WORK, "run-970", "beats", f"{n:02d}"), fv

    def test_a_beat_writes_its_files(self):
        d, fv = self.go(1)
        self.assertEqual(sorted(os.listdir(d)), sorted(beats.FILES))
        rec = json.load(open(f"{d}/record.json")); pool = json.load(open(f"{d}/pool.json")); credit = json.load(open(f"{d}/credit.json"))
        self.assertEqual((rec["target"], rec["chosen"].split("-")[0], rec["weak"]), ("green liquid in a glass", "fx:green", False))
        self.assertEqual(list(pool["beats"]), ["1"]); self.assertEqual(pool["model"], "test:colour")                  # that beat's pool only
        self.assertEqual((credit["scene"], credit["source"]), (1, "Fixture")); self.assertIsInstance(json.load(open(f"{d}/log.json")), list)
        win = next(c for c in rec["candidates"] if c["id"] == rec["chosen"]); self.assertEqual((win["vision"]["action"], win["vision"]["provider"]), ("ok", "fake"))
        self.assertEqual(len(fv.looks), 1)                                                                            # one image call for the one clip that was cut
        self.assertEqual(sorted(os.listdir(os.path.dirname(d))), ["01"])                                              # the scratch folder is gone: only the artifact folder is left

    def test_cut_length_is_the_estimated_spoken_length(self):
        d, _ = self.go(1)                                                                                              # 17 words: 17 / 2.6 + 1.5 s
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"{d}/clip.mp4"], capture_output=True, text=True).stdout)
        self.assertAlmostEqual(dur, beats.est_cut(SCENES[1]["text"]), delta=0.3)
        d, _ = self.go(0)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"{d}/clip.mp4"], capture_output=True, text=True).stdout)
        self.assertAlmostEqual(dur, 3.5, delta=0.3)                                                                    # two words: the 3.5 s floor

    def test_no_clip_at_threshold_is_a_result_too(self):
        scenes = [dict(SCENES[0], target="zebra running", shot={"query": "zebra"})] + SCENES[1:]
        d, _ = self.go(0, scenes)
        rec = json.load(open(f"{d}/record.json")); self.assertEqual((rec["chosen"], rec["weak"]), (None, True)); self.assertFalse(os.path.exists(f"{d}/clip.mp4"))
        self.assertIsNone(json.load(open(f"{d}/credit.json"))); self.assertIn("record.json", os.listdir(d))

    def test_motion_floor_comes_from_the_beats_own_pool(self):
        notes = []; real = R.motion_floor
        with mock.patch.object(R, "motion_floor", lambda pool: notes.append(sorted(c["id"] for c in pool)) or real(pool)):
            self.go(2)
        self.assertEqual(len(notes), 1)                                                                                # computed once, from this beat's candidates only
        self.assertTrue(notes[0] and all(i.startswith("fx:blue") for i in notes[0]), notes)


class FakeFootage:
    """Stands in for the stock provider in merge(): find() records its calls and 'cuts' by writing a file."""
    is_footage = True
    def __init__(self, picks=None): self.calls, self.picks = [], dict(picks or {})
    def find(self, scenes, durs, folder, brain=None, log=print, threshold=None, embedder=None, vision=None, only=None, exclude=(), deadline=None):
        n = only[0]; self.calls.append({"beat": n, "dur": durs[n], "exclude": set(exclude), "threshold": threshold}); cid = self.picks.get(n)
        os.makedirs(f"{folder}/clips", exist_ok=True)
        if cid: open(f"{folder}/clips/{n:02d}.mp4", "wb").write(f"redo-{n}-{cid}".encode())
        self.retrieval = {str(n): beat_record(n, cid, 0.4)}; self.pool = {"model": "m", "beats": {str(n): {"target": f"t{n}", "query": "q", "candidates": [{"id": cid}]}}}
        return [{"scene": n, "source": "Redo", "title": cid, "author": "", "license": "", "url": f"u-{cid}"}] if cid else []


def beat_record(n, cid, score, target=None):
    return {"target": target or SCENES[n]["target"], "query": "q", "retry_query": None, "threshold": 0.3, "model": "m", "chosen": cid, "score": score if cid else None,
            "best_score": score, "weak": not cid, "candidates": [{"id": cid, "score": score}] if cid else []}


def put_beat(work, n, cid, score, folder=None, target=None, clip=True, log=None):
    d = os.path.join(work, "beats", folder or f"{n:02d}"); os.makedirs(d, exist_ok=True)
    if cid and clip: open(f"{d}/clip.mp4", "wb").write(f"job-{n}-{cid}".encode())
    json.dump({"model": "m", "beats": {str(n): {"target": f"t{n}", "query": "q", "candidates": [{"id": cid}]}}}, open(f"{d}/pool.json", "w"))
    json.dump({"scene": n, "source": "Job", "title": cid, "author": "", "license": "", "url": f"u-{cid}"} if cid else None, open(f"{d}/credit.json", "w"))
    json.dump(log or [], open(f"{d}/log.json", "w")); json.dump(beat_record(n, cid, score, target), open(f"{d}/record.json", "w"))


class Merge(Base):
    def setUp(self):
        super().setUp(); self.work = os.path.join(self.tmp, "w"); os.makedirs(self.work); self.logs = []; self.embedders = 0
        self.scenes = R.ensure_targets([dict(s) for s in SCENES]); self.durs = [2.0, 3.0, 4.0]

    def merge(self, footage=None, **kw):
        def load(): self.embedders += 1; return ColourEmbedder(), 0.3
        return beats.merge(None, self.scenes, self.durs, self.work, footage or FakeFootage(), log=self.logs.append, load_embedder=load, **kw)

    def clip(self, n): return open(f"{self.work}/clips/{n:02d}.mp4", "rb").read().decode()

    def test_results_are_used_without_calling_find(self):
        for n, cid in enumerate(("a", "b", "c")): put_beat(self.work, n, cid, 0.5 + n / 10, log=[f"line from beat {n}"])
        ff = FakeFootage(); credits, ret, pool = self.merge(ff)
        self.assertEqual(ff.calls, []); self.assertEqual(self.embedders, 0)                                              # nothing searched, CLIP not even loaded
        self.assertEqual([self.clip(n) for n in range(3)], ["job-0-a", "job-1-b", "job-2-c"])                          # clips/NN.mp4
        self.assertEqual(list(ret), ["0", "1", "2"]); self.assertEqual([ret[k]["chosen"] for k in ret], ["a", "b", "c"])  # records in scene order
        self.assertEqual([c["scene"] for c in credits], [0, 1, 2]); self.assertEqual(sorted(pool["beats"]), ["0", "1", "2"]); self.assertEqual(pool["model"], "m")
        self.assertIn("line from beat 1", self.logs)                                                                    # each job's log lines are replayed in the run's log

    def test_artifact_folder_names_work_too(self):
        for n, cid in enumerate(("a", "b", "c")): put_beat(self.work, n, cid, 0.5, folder=f"beat-{n:02d}")
        self.assertTrue(beats.has_results(self.work)); self.assertEqual([r["chosen"] for r in self.merge()[1].values()], ["a", "b", "c"])
        self.assertFalse(beats.has_results(os.path.join(self.tmp, "nowhere")))

    def test_same_clip_the_better_score_keeps_it_and_the_other_beat_runs_again_without_it(self):
        put_beat(self.work, 0, "a", 0.50); put_beat(self.work, 1, "b", 0.60); put_beat(self.work, 2, "a", 0.70)
        ff = FakeFootage(picks={0: "z"}); credits, ret, pool = self.merge(ff)
        self.assertEqual([(c["beat"], c["exclude"]) for c in ff.calls], [(0, {"a", "b"})]); self.assertEqual(ff.calls[0]["dur"], 2.0)   # ran again once, without every clip held; with the voice length
        self.assertEqual([ret[k]["chosen"] for k in ret], ["z", "b", "a"]); self.assertEqual([self.clip(n) for n in range(3)], ["redo-0-z", "job-1-b", "job-2-a"])
        self.assertEqual(ff.calls[0]["threshold"], 0.3); self.assertEqual(self.embedders, 1)
        self.assertTrue(any("running it again" in m and "shot 3" in m for m in self.logs), self.logs)
        self.assertEqual([c["url"] for c in credits], ["u-z", "u-b", "u-a"])
        ids = [r["chosen"] for r in ret.values()]; self.assertEqual(len(ids), len(set(ids)))

    def test_a_tie_goes_to_the_earlier_beat(self):
        put_beat(self.work, 0, "a", 0.5); put_beat(self.work, 1, "b", 0.5); put_beat(self.work, 2, "a", 0.5)
        ff = FakeFootage(picks={2: "y"}); _, ret, _ = self.merge(ff)
        self.assertEqual([c["beat"] for c in ff.calls], [2]); self.assertEqual(ret["0"]["chosen"], "a"); self.assertEqual(ret["2"]["chosen"], "y")

    def test_a_beat_with_no_result_is_run_again_here(self):
        put_beat(self.work, 0, "a", 0.5); put_beat(self.work, 2, "c", 0.5)
        ff = FakeFootage(picks={1: "m"}); credits, ret, _ = self.merge(ff)
        self.assertEqual([(c["beat"], c["exclude"]) for c in ff.calls], [(1, {"a", "c"})]); self.assertEqual(self.clip(1), "redo-1-m"); self.assertEqual(list(ret), ["0", "1", "2"])
        self.assertTrue(any("no result from the job for shot 2" in m for m in self.logs), self.logs); self.assertEqual([c["scene"] for c in credits], [0, 1, 2])

    def test_unfinished_or_stale_results_count_as_missing(self):
        put_beat(self.work, 0, "a", 0.5); put_beat(self.work, 1, "b", 0.5, clip=False)                                  # the clip never arrived
        put_beat(self.work, 2, "c", 0.5, target="a different target")                                                  # made for another script
        os.makedirs(f"{self.work}/beats/03"); open(f"{self.work}/beats/03/clip.mp4", "w").write("x")                    # a folder without record.json
        ff = FakeFootage(picks={1: "p", 2: "q"}); _, ret, _ = self.merge(ff)
        self.assertEqual([c["beat"] for c in ff.calls], [1, 2]); self.assertEqual([ret[k]["chosen"] for k in ret], ["a", "p", "q"])
        self.assertEqual(ff.calls[1]["exclude"], {"a", "p"})                                                            # the second re-run also sees what the first one took

    def test_a_beat_that_found_nothing_is_not_run_again(self):
        put_beat(self.work, 0, "a", 0.5); put_beat(self.work, 1, None, 0.1); put_beat(self.work, 2, "c", 0.5)
        os.makedirs(f"{self.work}/clips"); open(f"{self.work}/clips/01.mp4", "w").write("stale")
        ff = FakeFootage(); credits, ret, _ = self.merge(ff)
        self.assertEqual(ff.calls, []); self.assertFalse(os.path.exists(f"{self.work}/clips/01.mp4")); self.assertTrue(ret["1"]["weak"]); self.assertEqual([c["scene"] for c in credits], [0, 2])


class RenderUsesBeats(Base):
    """pipeline.finish_render with the heavy parts (voice, reel, QA, upload, CLIP) replaced: the footage step takes the beat results, or the old serial find."""
    def render(self, setup, footage=None, patch_embedder=True):
        run = make_run(self.tmp); W = run.work; setup(W)
        class Voice:
            is_async = False
            def speak(self, lines, folder): return [2.0] * len(lines)
        class FakeReel:
            def __init__(self, *a, **k): self.starts, self.durs = [], []
            def build(self, out): return 30.0
        real_get = providers.get
        def get(kind, cfg, ctx):
            if kind == "voice": return Voice()
            if kind == "music": return object()
            return footage if (kind == "footage" and footage is not None) else real_get(kind, cfg, ctx)
        qa = []
        with mock.patch.object(providers, "get", get), mock.patch("engine.reel.align.align", lambda lines, folder: ([[{"word": "x", "start": 0, "end": 1}]] * len(lines), ["1/1"])), \
             mock.patch("engine.reel.render.Reel", FakeReel), mock.patch("engine.reel.render.loudness", lambda p: -14.0), mock.patch.object(pipeline.contact, "timeline", lambda s, d: []), \
             mock.patch.object(pipeline, "upload", lambda r, p: None), mock.patch.object(pipeline, "do_qa", lambda *a: qa.append(a)), mock.patch.object(R, "ClipEmbedder", ColourEmbedder), \
             mock.patch.object(R, "threshold_for", lambda p, m: 0.3), mock.patch.object(pipeline, "brain", lambda r: None):
            pipeline.do_render(run, {})
        return run, W, qa

    def test_render_takes_the_beat_results_and_never_calls_find(self):
        class NoFind(FakeFootage):
            def find(self, *a, **k): raise AssertionError("find must not run when the beat jobs delivered")
        def setup(W):
            for n, cid in enumerate(("a", "b", "c")): put_beat(W, n, cid, 0.5, folder=f"beat-{n:02d}", target=R.derive_target(SCENES[n]))
        run, W, qa = self.render(setup, footage=NoFind())
        self.assertEqual([open(f"{W}/clips/{n:02d}.mp4", "rb").read() for n in range(3)], [f"job-{n}-{c}".encode() for n, c in enumerate("abc")])
        self.assertEqual(list(run.d["retrieval"]), ["0", "1", "2"]); self.assertEqual([c["scene"] for c in run.d["stages"]["render"]["output"]["credits"]], [0, 1, 2])
        self.assertEqual(run.d["retrieval_pool"]["candidates"], 3); self.assertTrue(os.path.exists(os.path.join(run.dir, "pool.json"))); self.assertEqual(len(qa), 1)

    def test_without_beat_results_the_serial_path_still_runs(self):
        class Serial(FakeFootage):
            def find(self, scenes, durs, folder, **k):
                self.calls.append(k); os.makedirs(f"{folder}/clips", exist_ok=True); self.retrieval = {"0": beat_record(0, "s", 0.5)}; self.pool = None
                return [{"scene": 0, "source": "S", "title": "s", "author": "", "license": "", "url": "u"}]
        ff = Serial(); run, W, _ = self.render(lambda W: None, footage=ff)
        self.assertEqual(len(ff.calls), 1); self.assertEqual(ff.calls[0]["threshold"], 0.3); self.assertEqual(run.d["retrieval"]["0"]["chosen"], "s")

    def test_delivered_grabber_clips_get_a_vision_record(self):
        class Grabber:
            is_async = True; is_footage = False
        def setup(W):
            os.makedirs(f"{W}/clips"); json.dump([{"scene": 0, "source": "YouTube"}, {"scene": 1, "source": "YouTube"}], open(f"{W}/credits.json", "w"))
            make_clip(f"{W}/clips/00.mp4", COLOURS["blue"]); make_clip(f"{W}/clips/01.mp4", COLOURS["green"])
        fv = FakeVision()
        with mock.patch.object(V, "Vision", lambda *a, **k: fv), mock.patch.object(CF, "RETRY_WAIT", 0), mock.patch.object(R, "probe", R.probe):
            run, W, qa = self.render(setup, footage=Grabber())
        ret = run.d["retrieval"]
        for b in ("0", "1"):
            win = next(c for c in ret[b]["candidates"] if c["id"] == ret[b]["chosen"]); self.assertEqual((win["vision"]["action"], win["vision"]["provider"]), ("ok", "fake"))
        self.assertEqual(len(fv.looks), 2); self.assertEqual(len(fv.judges), 2)                                         # one image call and one judge call per delivered clip
        from engine import confirm, watermark
        self.assertIsNone(confirm.qa_check(ret)); self.assertTrue(watermark.qa_check(watermark.chosen_results(ret))["pass"])   # the QA lines are built from them again

    def test_delivered_clips_without_any_vision_model_say_so(self):
        run = make_run(self.tmp); W = run.work; os.makedirs(f"{W}/clips"); make_clip(f"{W}/clips/00.mp4", COLOURS["red"])
        scenes = R.ensure_targets([dict(SCENES[0])]); ret = R.score_delivered(scenes, W, ColourEmbedder(), 0.3)
        class Off:
            def available(self): return False
        with mock.patch.object(V, "Vision", lambda *a, **k: Off()), mock.patch.object(pipeline, "brain", lambda r: None):
            pipeline.confirm_delivered(run, ret, scenes, W)
        win = ret["0"]["candidates"][0]; self.assertEqual(win["vision"], {"action": "ok", "unchecked": "no vision model available"}); self.assertEqual(confirm_qa(ret)["level"], "warning")


def confirm_qa(ret):
    from engine import confirm
    return confirm.qa_check(ret)


class WorkflowFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wf = yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "stage.yml"))); cls.jobs = cls.wf["jobs"]
        cls.raw = open(os.path.join(ROOT, ".github", "workflows", "stage.yml")).read()

    def test_three_jobs_wired_plan_beat_stage(self):
        self.assertEqual(list(self.jobs), ["plan", "beat", "stage", "autoloop"])
        self.assertEqual(self.jobs["beat"]["needs"], "plan"); self.assertEqual(self.jobs["stage"]["needs"], ["plan", "beat"])
        cond = self.jobs["stage"]["if"]
        for part in ("always()", "needs.plan.result == 'success'", "needs.beat.result == 'success'", "needs.beat.result == 'skipped'", "needs.beat.result == 'failure'"): self.assertIn(part, cond)
        self.assertIn("needs.plan.outputs.count != '0'", self.jobs["beat"]["if"])

    def test_beat_is_a_matrix_of_ten_that_never_commits(self):
        b = self.jobs["beat"]; st = b["strategy"]
        self.assertIs(st["fail-fast"], False); self.assertEqual(st["max-parallel"], 10); self.assertIn("fromJSON(needs.plan.outputs.beats)", st["matrix"]["beat"])
        steps = b["steps"]; text = json.dumps(steps)
        self.assertIn("engine.beats run", text); self.assertNotIn("save.sh", text); self.assertNotIn("git push", text)
        up = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@v4")); self.assertEqual(up["with"]["retention-days"], 1); self.assertTrue(up["with"]["name"].startswith("beat-"))
        self.assertEqual(b["env"]["BEAT"], "${{ matrix.beat }}")

    def test_plan_is_light(self):
        steps = json.dumps(self.jobs["plan"]["steps"])
        self.assertIn("pip install -q pyyaml", steps); self.assertNotIn("requirements.txt", steps); self.assertNotIn("ffmpeg", steps); self.assertIn("engine.beats plan", steps)
        self.assertIn("beats", self.jobs["plan"]["outputs"])

    def test_stage_job_downloads_the_beats_then_runs_and_saves(self):
        steps = self.jobs["stage"]["steps"]; names = [s.get("name") or s.get("uses") or "" for s in steps]
        dl = next(s for s in steps if str(s.get("uses", "")).startswith("actions/download-artifact@v4")); self.assertEqual(dl["with"]["pattern"], "beat-*"); self.assertIn("/beats", dl["with"]["path"])
        self.assertLess(steps.index(dl), names.index("Run stage")); self.assertIn("save.sh", steps[-1]["run"]); self.assertEqual(steps[-1]["if"], "always()")

    def test_beat_and_stage_share_the_environment(self):
        self.assertEqual({k: v for k, v in self.jobs["beat"]["env"].items() if k != "BEAT"}, self.jobs["stage"]["env"])
        for need in ("ffmpeg", "requirements.txt", "actions/cache@v4", "engine.models", '"cache": "pip"'):
            for j in ("beat", "stage"): self.assertIn(need, json.dumps(self.jobs[j]["steps"]), (j, need))

    def test_new_stages_without_a_run_id(self):
        run = next(s for s in self.jobs["stage"]["steps"] if s.get("name") == "Run stage")["run"]
        for stage in ("accuracy", "sources"): self.assertIn(f'"$STAGE" = "{stage}"', run); self.assertIn(stage, self.wf[True if True in self.wf else "on"]["workflow_dispatch"]["inputs"]["stage"]["description"])


if __name__ == "__main__":
    unittest.main()
