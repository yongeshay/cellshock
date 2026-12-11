"""The autonomous loop: phase order and logging, human gate, dispatch + ledger caps, autoscript, per-process model budget, report, workflow YAML. No network, no models.
Run: python -m unittest tests.test_autoloop_loop"""
import argparse, contextlib, io, json, os, shutil, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml  # noqa: E402
from engine import pipeline, usage  # noqa: E402
from engine.autoloop import budget as B, loop  # noqa: E402
from engine.providers.brain import claude  # noqa: E402
from tests.test_derived_mode import Base, BRIEF, FakeBrain, Stub  # noqa: E402


def args(**kw):
    d = dict(niches_count=3, per_platform=5, top=25, reels=12, autonomous=True, dispatch=True, save=False); d.update(kw); return argparse.Namespace(**d)


class LoopCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.tmp)
        self.ledger = B.Ledger(os.path.join(self.tmp, "data", "autoloop", "ledger.json")); self.calls = []
        self.old_runs = pipeline.RUNS; pipeline.RUNS = os.path.join(self.tmp, "runs"); self.addCleanup(setattr, pipeline, "RUNS", self.old_runs)
        usage.reset(); self.addCleanup(usage.reset)

    def phases(self, fail=(), rows=None, **over):
        rows = rows if rows is not None else [{"rank": i + 1, "hash": f"h{i}", "niche": "n", "score": 1.0, "run_id": f"run-{i + 1:03d}"} for i in range(30)]
        def mk(name, ret=None):
            def f(*a):
                self.calls.append((name, a))
                if name in fail: raise RuntimeError(f"{name} boom")
                return ret
            return f
        p = {"niches": mk("niches", {"niches": ["a"]}), "ingest": mk("ingest", {"ok": 1}), "teardown": mk("teardown", {"done": 2}), "briefs": mk("briefs", rows),
             "autoscript": mk("autoscript", {"stages": {}}), "dispatch": mk("dispatch", {"cmd": "x"}), "save": mk("save")}
        p.update(over); return p

    def go(self, a=None, **kw):
        l = loop.Loop(a or args(), root=self.tmp, ledger=self.ledger, phases=self.phases(**kw))
        with contextlib.redirect_stdout(io.StringIO()): out = l.run()
        return l, out

    def log(self): return [json.loads(x) for x in open(os.path.join(self.tmp, "data", "autoloop", "loop_log.jsonl"))]
    def names(self): return [n for n, _ in self.calls]


class Phases(LoopCase):
    def test_phases_run_in_order_and_each_is_logged(self):
        self.go(args(reels=2))
        self.assertEqual(self.names(), ["niches", "ingest", "teardown", "briefs", "autoscript", "dispatch", "autoscript", "dispatch"])
        rows = self.log(); self.assertEqual([r["phase"] for r in rows][:5], ["start", "niches", "ingest", "teardown", "briefs"])
        for r in rows: self.assertEqual(set(r), {"t", "phase", "ok", "detail"})
        self.assertTrue(all(r["ok"] for r in rows)); self.assertEqual(rows[-1]["phase"], "done")

    def test_failing_phase_is_logged_and_later_phases_still_run(self):
        self.go(args(reels=1), fail=("niches", "ingest"))
        self.assertEqual(self.names()[:4], ["niches", "ingest", "teardown", "briefs"]); self.assertIn("dispatch", self.names())
        bad = [r for r in self.log() if not r["ok"]]; self.assertEqual([r["phase"] for r in bad], ["niches", "ingest"]); self.assertIn("boom", bad[0]["detail"])

    def test_systemexit_in_a_phase_does_not_abort_the_loop(self):
        def exits(*a): raise SystemExit("ANTHROPIC_API_KEY is not set")
        self.go(args(reels=1), teardown=exits); self.assertIn("dispatch", self.names())
        self.assertIn("ANTHROPIC_API_KEY", [r for r in self.log() if r["phase"] == "teardown"][0]["detail"])

    def test_failed_briefs_means_no_reels_but_the_loop_finishes(self):
        l, out = self.go(fail=("briefs",)); self.assertEqual(out["scripted"], []); self.assertNotIn("autoscript", self.names()); self.assertEqual(self.log()[-1]["phase"], "done")

    def test_save_runs_after_each_phase_and_before_a_dispatch(self):
        self.go(args(reels=1, save=True)); n = self.names()
        self.assertLess(max(i for i, x in enumerate(n) if x == "save"), len(n)); self.assertEqual(n[n.index("dispatch") - 1], "save")
        self.assertEqual(n[:2], ["niches", "save"])

    def test_failed_save_before_dispatch_blocks_that_dispatch(self):
        l, out = self.go(args(reels=1, save=True), fail=("save",)); self.assertNotIn("dispatch", self.names()); self.assertEqual(out["dispatched"], [])


class HumanGate(LoopCase):
    def test_without_autonomous_nothing_is_scripted_or_dispatched(self):
        l, out = self.go(args(autonomous=False, dispatch=True))
        self.assertNotIn("autoscript", self.names()); self.assertNotIn("dispatch", self.names()); self.assertEqual(out["dispatched"], [])
        self.assertTrue(any(r["phase"] == "autoscript" and not r["ok"] and "human gate" in r["detail"] for r in self.log()))
        briefs_call = [a for n, a in self.calls if n == "briefs"][0]; self.assertFalse(briefs_call[0].autonomous)   # the real phase passes dry=True for it

    def test_autonomous_without_dispatch_scripts_only(self):
        self.go(args(dispatch=False, reels=2)); self.assertEqual(self.names().count("autoscript"), 2); self.assertNotIn("dispatch", self.names())


class Dispatch(LoopCase):
    def test_command_is_built_correctly(self):
        self.assertEqual(loop.dispatch_cmd("run-007", "autoloop-2026-12-11"),
                         ["gh", "workflow", "run", "stage.yml", "--ref", "autoloop-2026-12-11", "-f", "stage=render", "-f", "run_id=run-007", "-f", "params={}"])

    def test_real_dispatch_runs_gh_with_that_command(self):
        with mock.patch.object(loop.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as r:
            loop._dispatch("run-007", "brx", self.tmp)
        self.assertEqual(r.call_args[0][0], loop.dispatch_cmd("run-007", "brx"))
        with mock.patch.object(loop.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="no")), self.assertRaises(RuntimeError): loop._dispatch("run-007", "brx", self.tmp)

    def test_dispatch_uses_the_current_branch_and_run_ids_in_briefs_order(self):
        with mock.patch.dict(os.environ, {"GITHUB_REF_NAME": "my-branch"}): self.go(args(reels=3))
        d = [a for n, a in self.calls if n == "dispatch"]; self.assertEqual([x[0] for x in d], ["run-001", "run-002", "run-003"]); self.assertEqual({x[1] for x in d}, {"my-branch"})

    def test_reels_cap_flag(self):
        l, out = self.go(args(reels=4)); self.assertEqual(out["dispatched"], ["run-001", "run-002", "run-003", "run-004"])

    def test_stops_at_the_25_reel_cap(self):
        for _ in range(23): self.ledger.note_reel()
        l, out = self.go(args(reels=12)); self.assertEqual(out["dispatched"], ["run-001", "run-002"]); self.assertFalse(self.ledger.can_reel())
        self.assertEqual(self.names().count("autoscript"), 2); self.assertTrue(any("reel cap" in r["detail"] for r in self.log()))

    def test_each_dispatch_reserves_the_per_reel_budget_and_stops_below_it(self):
        self.ledger.note_spend(2.0 - 2.5 * loop.RESERVE_PER_REEL)   # room for two reserves, not three
        l, out = self.go(args(reels=12)); self.assertEqual(len(out["dispatched"]), 2)
        self.assertLessEqual(self.ledger.status()["spend_usd"], 2.0); self.assertTrue(any("per-reel reserve" in r["detail"] for r in self.log()))

    def test_failed_dispatch_reserves_and_counts_nothing(self):
        l, out = self.go(args(reels=2), fail=("dispatch",)); self.assertEqual(out["dispatched"], []); self.assertEqual(self.ledger.status()["reels"]["made"], 0); self.assertEqual(self.ledger.status()["spend_usd"], 0)

    def test_autoscript_budget_error_stops_the_reels(self):
        def broke(*a): raise SystemExit("model budget reached: $1 spent")
        l, out = self.go(args(reels=5), autoscript=broke); self.assertEqual(out["dispatched"], []); self.assertEqual(self.names().count("dispatch"), 0)
        self.assertTrue(any("model budget reached" in r["detail"] for r in self.log() if r["phase"] == "reels"))

    def test_a_failing_autoscript_skips_that_run_only(self):
        n = []
        def flaky(rid, budget):
            n.append(rid)
            if rid == "run-001": raise RuntimeError("x")
        l, out = self.go(args(reels=2), autoscript=flaky); self.assertEqual(out["dispatched"], ["run-002"])


class Autoscript(Base):
    def test_stops_before_render_with_autonomous_approval_and_is_idempotent(self):
        rid = pipeline.new_derived_run(BRIEF, {"tagline": "t"}); run = pipeline.Run(rid)
        with mock.patch.object(pipeline, "do_render", side_effect=AssertionError("render must not run")), contextlib.redirect_stdout(io.StringIO()):
            pipeline.do_autoscript(run, {"model_budget_usd": 0.08}); n = len(self.brain.calls)
            run = pipeline.Run(rid)
            for st in ("research", "ideas", "script", "approval"): self.assertIn(st, run.d["stages"])
            self.assertNotIn("render", run.d["stages"]); self.assertEqual(run.out("approval"), {"choice": "B", "note": "", "by": "autonomous"})
            self.assertEqual(run.out("script")["final"][0]["text"], "Bees dance to give directions."); self.assertEqual(run.cfg["model_budget_usd"], 0.08)
            pipeline.do_autoscript(pipeline.Run(rid), {})   # again: nothing is redone
        self.assertEqual(len(self.brain.calls), n); self.assertEqual(pipeline.Run(rid).cfg["model_budget_usd"], 0.08)

    def test_resumes_from_a_written_script_waiting_for_approval(self):
        run = self.derived()
        with contextlib.redirect_stdout(io.StringIO()): pipeline.do_research(run, {})   # the human-gate path: script written, approval waiting
        self.assertEqual(pipeline.Run(run.id).d["stages"]["approval"]["status"], "waiting"); n = len(self.brain.calls)
        with mock.patch.object(pipeline, "do_render", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()): pipeline.do_autoscript(pipeline.Run(run.id), {})
        self.assertEqual(pipeline.Run(run.id).out("approval")["by"], "autonomous"); self.assertEqual(len(self.brain.calls), n)   # nothing was written again

    def test_refuses_a_run_without_a_brief(self):
        run = pipeline.Run("run-960", create=True)
        with self.assertRaises(SystemExit): pipeline.do_autoscript(run, {})

    def test_stages_are_registered(self): self.assertIn("autoscript", pipeline.STAGES); self.assertIn("autoloop_report", pipeline.STAGES)

    def test_autorun_still_renders(self):
        rid = pipeline.new_derived_run(BRIEF, {"tagline": "t"}); run = pipeline.Run(rid)
        with mock.patch.object(pipeline, "do_render") as r, contextlib.redirect_stdout(io.StringIO()): pipeline.do_autorun(run, {})
        r.assert_called_once()


class ModelBudget(unittest.TestCase):
    def setUp(self): usage.reset(); self.addCleanup(usage.reset)

    def test_cap_raises_before_the_call_that_would_cross_it(self):
        usage.record("claude", claude.SONNET, 10_000, 2_000)   # 0.02 + 0.02 = $0.04 spent in this process
        with mock.patch.dict(os.environ, {"MODEL_BUDGET_USD": "0.05", "ANTHROPIC_API_KEY": "k"}), mock.patch.object(claude.urllib.request, "urlopen", side_effect=AssertionError("no http")):
            b = claude.Claude({}, None)
            with self.assertRaises(SystemExit) as cm: b.ask("s", "hello", role="write", max_tokens=1000)   # next call is estimated at ~$0.01+ -> crosses
        self.assertIn("model budget reached", str(cm.exception))

    def test_call_under_the_cap_goes_through_and_is_counted(self):
        class R:
            def read(self): return json.dumps({"content": [{"type": "text", "text": "hi"}], "usage": {"input_tokens": 100, "output_tokens": 50}}).encode()
        with mock.patch.dict(os.environ, {"MODEL_BUDGET_USD": "1.00", "ANTHROPIC_API_KEY": "k"}), mock.patch.object(claude.urllib.request, "urlopen", return_value=R()), mock.patch.object(claude.json, "load", side_effect=lambda r: json.loads(r.read())):
            self.assertEqual(claude.Claude({}, None).ask("s", "p", role="classify", max_tokens=100), "hi")
        self.assertGreater(usage.spent(), 0)

    def test_no_env_means_no_cap_and_bad_env_is_an_error(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MODEL_BUDGET_USD", None); self.assertIsNone(usage.check_budget(claude.SONNET, 10 ** 6, 10 ** 6))
        with mock.patch.dict(os.environ, {"MODEL_BUDGET_USD": "abc"}), self.assertRaises(SystemExit): usage.check_budget(claude.SONNET, 1, 1)

    def test_calls_merged_from_beat_jobs_do_not_count_as_this_process_spend(self):
        usage.add([{"est_usd": 5.0}]); self.assertEqual(usage.spent(), 0); usage.drain(); self.assertEqual(usage.spent(), 0)

    def test_image_size_is_not_counted_by_its_base64(self):
        body = {"system": "", "messages": [{"role": "user", "content": [{"type": "image", "source": {"data": "A" * 300000}}, {"type": "text", "text": "q"}]}]}
        self.assertLess(claude.Claude._input_tokens(body), 2000)

    def test_budget_split_between_beat_jobs_and_the_stage(self):
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp); os.makedirs(os.path.join(tmp, "run-001"))
        json.dump({"settings": {"model_budget_usd": 0.08}}, open(os.path.join(tmp, "run-001", "run.json"), "w"))
        beat, stage = usage.budget_for("run-001", "beat", 10, tmp), usage.budget_for("run-001", "stage", 10, tmp)
        self.assertAlmostEqual(beat * usage.MAX_BEATS + stage, 0.08, places=5); self.assertAlmostEqual(beat, 0.0048, places=6)
        self.assertEqual(usage.budget_for("run-001", "stage", 0, tmp), 0.08)   # no beat jobs: the stage has all of it
        self.assertIsNone(usage.budget_for("run-404", "stage", 0, tmp))


class Report(unittest.TestCase):
    def test_totals_from_fixture_runs(self):
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp); data = os.path.join(tmp, "data", "autoloop"); runs = os.path.join(tmp, "runs")
        os.makedirs(os.path.join(data, "teardowns")); os.makedirs(os.path.join(runs, "run-001")); os.makedirs(os.path.join(runs, "run-002"))
        w = lambda p, o: json.dump(o, open(p, "w"))
        w(os.path.join(data, "niches.json"), {"niches": []}); w(os.path.join(data, "coverage.json"), {"youtube": {"ok": 2}}); w(os.path.join(data, "ledger.json"), {"spend_usd": 0.1})
        w(os.path.join(data, "briefs.json"), [{"rank": 1, "hash": "h1", "niche": "a", "score": 2.0, "run_id": "run-001"}, {"rank": 2, "hash": "h2", "niche": "b", "score": 1.0, "run_id": "run-002"}])
        for h, p in (("t1", "youtube"), ("t2", "youtube"), ("t3", "tiktok")): w(os.path.join(data, "teardowns", h + ".json"), {"platform": p})
        w(os.path.join(data, "teardowns", "t4.json"), {"platform": "instagram", "error": "x"})   # failed teardowns are not counted
        call = lambda stage, i, o, usd, prov="claude": {"stage": stage, "purpose": "p", "provider": prov, "model": "claude-haiku-5-5", "input_tokens": i, "output_tokens": o, "web_searches": 0, "est_usd": usd}
        usage.append_jsonl(os.path.join(data, "usage.jsonl"), [call("teardown", 1000, 100, 0.01)])
        usage.append_jsonl(os.path.join(runs, "run-001", "usage.jsonl"), [call("script", 2000, 200, 0.02), call("qa", 500, 50, 0.005, "gemini")])
        usage.append_jsonl(os.path.join(runs, "run-002", "usage.jsonl"), [call("script", 300, 30, 0.003)])
        w(os.path.join(runs, "run-001", "run.json"), {"stages": {"script": {"status": "done"}, "render": {"status": "done", "output": {"file": "run-001-v1.mp4"}}, "qa": {"status": "done", "output": {"verdict": "Passed."}}}, "cost": {"est_usd": 0.025}})
        w(os.path.join(runs, "run-002", "run.json"), {"stages": {"script": {"status": "done"}, "approval": {"status": "approved"}}})
        with mock.patch.dict(os.environ, {"GITHUB_REPOSITORY": "o/r"}): out = loop.report(root=tmp, runs_dir=runs)
        t = out["totals"]
        self.assertEqual((t["calls"], t["input_tokens"], t["output_tokens"]), (4, 3800, 380)); self.assertAlmostEqual(t["est_usd"], 0.038, places=6); self.assertAlmostEqual(t["loop_est_usd"], 0.01, places=6)
        self.assertEqual((t["reels_generated"], t["briefs"]), (1, 2)); self.assertEqual(t["teardowns_by_platform"], {"youtube": 2, "tiktok": 1, "instagram": 0})
        r1, r2 = out["runs"]; self.assertEqual(r1["video"], "run-001-v1.mp4"); self.assertEqual(r1["asset_url"], "https://github.com/o/r/releases/download/run-001/run-001-v1.mp4")
        self.assertEqual((r1["qa"], r1["providers"], r1["cost"]["est_usd"]), ("Passed.", ["claude", "gemini"], 0.025)); self.assertIsNone(r2["video"]); self.assertEqual(r2["stages"]["approval"], "approved")
        self.assertEqual(json.load(open(os.path.join(data, "report.json")))["totals"], t); self.assertEqual(out["files"]["coverage.json"], {"youtube": {"ok": 2}})

    def test_empty_directory_does_not_crash(self):
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp); out = loop.report(root=tmp, runs_dir=os.path.join(tmp, "runs")); self.assertEqual(out["totals"]["calls"], 0)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.y = yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "autoloop.yml"))); self.job = self.y["jobs"]["loop"]; self.steps = self.job["steps"]

    def test_inputs_permissions_timeout_and_env(self):
        self.assertEqual({k: v["default"] for k, v in self.y[True]["workflow_dispatch"]["inputs"].items()}, {"niches_count": "3", "per_platform": "5", "top": "25", "reels": "12"})
        self.assertEqual(self.y["permissions"], {"contents": "write", "actions": "write"}); self.assertEqual(self.job["timeout-minutes"], 150)
        for k in ("ANTHROPIC_API_KEY", "APIFY_TOKEN", "PIXABAY_API_KEY", "PEXELS_API_KEY"): self.assertIn(f"secrets.{k}", self.job["env"][k])
        self.assertEqual(self.job["env"]["GH_TOKEN"], "${{ github.token }}")

    def test_steps(self):
        text = json.dumps(self.steps)
        self.assertTrue(any(s.get("uses", "").startswith("actions/checkout") for s in self.steps)); py = [s for s in self.steps if s.get("uses", "").startswith("actions/setup-python")][0]
        self.assertEqual((py["with"]["python-version"], py["with"]["cache"]), ("3.11", "pip"))
        self.assertIn("pip install -q -r requirements.txt", text); self.assertIn("pip install -q -U yt-dlp", text); self.assertIn("ffmpeg-static-linux64-gpl-v1", text); self.assertIn("models-${{ hashFiles('engine/models.py') }}", text)
        self.assertIn("MODEL_BUDGET_USD", text); run = [s for s in self.steps if "engine.autoloop.loop" in s.get("run", "")][0]
        for f in ("--autonomous", "--dispatch", "--save", "inputs.niches_count", "inputs.per_platform", "inputs.top", "inputs.reels"): self.assertIn(f, run["run"])
        save = [s for s in self.steps if ".github/save.sh" in s.get("run", "")][0]; self.assertEqual(save["if"], "always()")
        up = [s for s in self.steps if s.get("uses", "").startswith("actions/upload-artifact")][0]
        self.assertIn("data/autoloop/loop_log.jsonl", up["with"]["path"]); self.assertIn("data/autoloop/coverage.json", up["with"]["path"]); self.assertEqual(up["if"], "always()")

    def test_stage_workflow_knows_the_new_stages_and_budget(self):
        s = open(os.path.join(ROOT, ".github", "workflows", "stage.yml")).read(); yaml.safe_load(s)
        self.assertIn('"$STAGE" = "autoloop_report"', s); self.assertEqual(s.count("engine.usage budget"), 2); self.assertIn("autoscript", s)
        self.assertIn("data/autoloop", open(os.path.join(ROOT, ".github", "save.sh")).read())

    def test_stage_yml_runs_the_loop_for_stage_autoloop(self):
        y = yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "stage.yml"))); job = y["jobs"]["autoloop"]; text = json.dumps(job["steps"])
        self.assertEqual(job["if"], "${{ inputs.stage == 'autoloop' }}"); self.assertEqual(job["permissions"], {"contents": "write", "actions": "write"}); self.assertEqual(job["timeout-minutes"], 150)
        for k in ("ANTHROPIC_API_KEY", "APIFY_TOKEN", "PIXABAY_API_KEY", "PEXELS_API_KEY"): self.assertIn(f"secrets.{k}", job["env"][k])
        self.assertEqual(job["env"]["GH_TOKEN"], "${{ github.token }}")
        run = [s for s in job["steps"] if "engine.autoloop.loop" in s.get("run", "")][0]["run"]
        for f in ("--autonomous", "--dispatch", "--save", "$NICHES_COUNT", "$PER_PLATFORM", "$TOP", "$REELS"): self.assertIn(f, run)
        self.assertIn("niches_count:3", text); self.assertIn("reels:12", text)
        self.assertIn("autoloop", y[True]["workflow_dispatch"]["inputs"]["stage"]["description"])
        for n in ("plan", "beat", "stage"): self.assertIn("inputs.stage != 'autoloop'", y["jobs"][n]["if"])
        self.assertIn("autoloop-{0}", y["concurrency"]["group"]); self.assertIn("run-{0}", y["concurrency"]["group"])


if __name__ == "__main__": unittest.main()
