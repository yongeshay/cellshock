"""Derived-brief runs, --autonomous and the autorun stage. No network, no models: a stand-in brain returns fixed JSON, providers are stubs.
Run: python -m unittest tests.test_derived_mode"""
import contextlib, io, json, os, shutil, sys, tempfile, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import pipeline, profiles, retrieval  # noqa: E402
from engine.agents import writers  # noqa: E402

BRIEF = {"angle": "Why bees dance", "hook": "A bee just told its hive where the food is.", "niche": "Bee science", "why_viral": "Everyone can picture it.",
         "beats": ["Bees waggle to give directions.", "The angle of the dance shows direction.", "The length of the dance shows distance."],
         "source_urls": ["https://example.org/bees"],
         "scenes": [{"text": "A bee just told its hive where the food is, using only a dance.", "target": "honey bee dancing on a honeycomb", "subject": "bee",
                     "shot": {"query": "honey bee honeycomb", "target": "honey bee dancing on a honeycomb", "alts": ["bee hive close up", "bees on comb"], "science": False}},
                    {"text": "The angle of the dance shows direction.", "target": "bees crowded on a honeycomb frame", "subject": "bees",
                     "shot": {"query": "bees on comb", "alts": ["beehive frame"], "science": False}},
                    {"text": "Follow {brand} for more.", "target": "beekeeper holding a frame of bees", "subject": "beekeeper",
                     "shot": {"query": "beekeeper frame", "alts": [], "science": False}}]}


class FakeBrain:
    """Answers by `purpose`. Records every call so tests can see what was asked."""
    def __init__(self, recommended="B"): self.calls = []; self.recommended = recommended
    def ask_json(self, system, prompt, role="write", purpose="", **kw):
        self.calls.append((role, purpose))
        if purpose == "ideas":
            if "Hook A (from the brief" in prompt: return {"hooks": [{"id": "A", "text": "WRONG, ignored"}, {"id": "B", "text": "Bees dance to give directions."}, {"id": "C", "text": "How bees map food."}], "recommended": self.recommended}
            return {"hooks": [{"id": "A", "text": "H a."}, {"id": "B", "text": "H b."}, {"id": "C", "text": "H c."}], "angle": "x", **({"recommended": self.recommended} if self.recommended else {})}
        if purpose == "script" and '"lines"' in prompt:
            return {"lines": [{"i": 0, "text": "A bee tells its hive where food is by dancing."}, {"i": 2, "text": "Follow Bee Science for more."}]}
        if purpose == "script_targets": return {"scenes": [{"beat": x["beat"], "subject": x["subject"] or "bee", "target": f"a {x['subject'] or 'bee'} in close view"} for x in json.loads(prompt.split("Scenes: ")[1].split("\nReturn")[0])]}
        if purpose == "fact_check": return {"pass": True, "detail": "ok"}
        if purpose == "package": return {"title": "T", "description": "D", "tags": []}
        raise AssertionError(f"unexpected brain call {purpose}")


class Stub:
    is_async = False
    def __init__(self, *a, **k): pass


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.old = (pipeline.RUNS, pipeline.WORK, profiles.DIR)
        self.pdir = os.path.join(self.tmp, "profiles"); shutil.copytree(os.path.join(ROOT, "profiles"), self.pdir)
        pipeline.RUNS, pipeline.WORK, profiles.DIR = os.path.join(self.tmp, "runs"), os.path.join(self.tmp, "work"), self.pdir
        self.brain = FakeBrain(); patch = mock.patch.object(pipeline, "brain", lambda r: self.brain); patch.start(); self.addCleanup(patch.stop)
        feeds = mock.patch("engine.feeds.items", side_effect=AssertionError("research/feeds must not be called")); self.feeds = feeds.start(); self.addCleanup(feeds.stop)
        self.addCleanup(self.cleanup)
    def cleanup(self): pipeline.RUNS, pipeline.WORK, profiles.DIR = self.old; shutil.rmtree(self.tmp)

    def derived(self, **settings):
        settings.setdefault("autonomous", False)   # tests that want the chain to render say so (and stub the render)
        rid = pipeline.new_derived_run(BRIEF, {"tagline": "bees, explained", "rules": ["Name the study."]}, settings=settings)
        return pipeline.Run(rid)


class Derived(Base):
    def test_new_derived_run_writes_valid_run_json(self):
        rid = pipeline.new_derived_run(BRIEF); d = json.load(open(os.path.join(pipeline.RUNS, rid, "run.json")))
        self.assertRegex(rid, r"^run-\d{3}$"); self.assertEqual(d["id"], rid)
        s = d["settings"]; self.assertEqual((s["render"]["format"], s["footage"]["provider"], s["footage"]["sources"], s["footage"]["candidates"]), ("footage", "stock", "pexels, pixabay, mixkit, archive", 12))
        self.assertEqual((s["brief_source"], s["autonomous"]), ("derived", True)); self.assertEqual(d["brief"]["hook"], BRIEF["hook"])
        self.assertEqual(d["profileId"], "bee-science"); self.assertEqual(d["stages"], {}); self.assertEqual(pipeline.new_derived_run(BRIEF), "run-002")
        self.assertEqual(pipeline.new_derived_run(BRIEF, run_id="run-777"), "run-777")
        with self.assertRaises(ValueError): pipeline.new_derived_run({"hook": "x"})

    def test_research_is_skipped_and_nothing_is_fetched(self):
        run = self.derived()
        with contextlib.redirect_stdout(io.StringIO()): pipeline.do_research(run, {})
        r = run.d["stages"]["research"]; self.assertEqual(r["status"], "done"); self.assertEqual(r["output"]["skipped"], "derived brief")
        p = r["output"]["picked"]; self.assertEqual(p["title"], "Why bees dance"); self.assertEqual(p["facts"], BRIEF["beats"]); self.assertEqual(p["url"], "https://example.org/bees")
        self.assertFalse(any(purpose.startswith("research") for _, purpose in self.brain.calls)); self.feeds.assert_not_called()

    def test_ideas_uses_the_brief_hook_as_a_plus_two(self):
        run = self.derived()
        with contextlib.redirect_stdout(io.StringIO()): pipeline.do_research(run, {})
        i = run.out("ideas"); self.assertEqual([h["id"] for h in i["hooks"]], ["A", "B", "C"]); self.assertEqual(i["hooks"][0]["text"], BRIEF["hook"])
        self.assertEqual(i["recommended"], "B"); self.assertIn(("write", "ideas"), self.brain.calls)

    def test_script_from_brief_keeps_beats_and_shots_and_validates(self):
        brand = profiles.brand(profiles.load("cellshock"))
        out = writers.script_from_brief(self.brain, brand, BRIEF, {"hooks": [{"id": "A", "text": BRIEF["hook"]}]})
        self.assertEqual(out["format"], "footage"); self.assertEqual(len(out["scenes"]), 3)
        for got, want in zip(out["scenes"], BRIEF["scenes"]):
            self.assertEqual(got["shot"], want["shot"]); self.assertEqual(got["subject"], want["subject"])
        self.assertEqual(out["scenes"][0]["text"], "A bee tells its hive where food is by dancing."); self.assertEqual(out["scenes"][1]["text"], BRIEF["scenes"][1]["text"])   # the brain did not return line 1: kept
        self.assertEqual(out["scenes"][2]["text"], "Follow Bee Science for more.")
        self.assertEqual(retrieval.validate_targets(out["scenes"], [brand["name"]]), [])                                  # already valid: nothing left to change
        self.assertTrue(all(retrieval.subject_ok(s["target"], s["subject"]) for s in out["scenes"]))
        self.assertEqual(out["seconds"], round(out["words"] / 2.6)); self.assertEqual(BRIEF["scenes"][0]["text"][:5], "A bee")   # the brief itself is not changed
        with self.assertRaises(SystemExit): writers.script_from_brief(self.brain, brand, {"scenes": []})

    def test_research_mode_is_unchanged(self):
        run = pipeline.Run("run-950", create=True)
        self.assertFalse(pipeline.derived(run)); self.assertFalse(pipeline.autonomous(run))
        self.assertNotIn("brief", run.d)


class Autonomous(Base):
    def run_chain(self, **kw):
        run = self.derived(); calls = []
        with mock.patch.object(pipeline, "finish_render", lambda r, v, fresh_art: calls.append((v, pipeline.scenes_of(r)))), \
             mock.patch.object(pipeline.providers, "get", lambda kind, cfg, ctx: Stub()), contextlib.redirect_stdout(io.StringIO()):
            pipeline.do_autorun(run, {})
        return pipeline.Run(run.id), calls

    def test_autorun_runs_the_chain_and_records_autonomous_approval(self):
        run, calls = self.run_chain()
        for st in ("research", "ideas", "script", "approval", "render"): self.assertIn(st, run.d["stages"])
        self.assertEqual(run.d["stages"]["approval"]["status"], "approved"); self.assertEqual(run.out("approval"), {"choice": "B", "note": "", "by": "autonomous"})
        self.assertEqual(len(calls), 1); self.assertEqual(calls[0][0], "v1"); self.assertEqual(calls[0][1][0]["text"], "Bees dance to give directions.")   # recommended hook B became line 0
        self.assertFalse([e for e in run.d["events"] if e["need"] == "you"]); self.assertFalse([e for e in run.d["events"] if e["agent"] == "you"])
        self.assertEqual(run.out("script")["final"][0]["text"], "Bees dance to give directions.")

    def test_missing_recommendation_defaults_to_a(self):
        self.brain = FakeBrain(recommended=None)
        run = pipeline.Run("run-951", create=True, settings={"autonomous": True}); run.stage("research", "done", {"picked": {"title": "t", "facts": ["f"]}})
        with mock.patch.object(pipeline, "finish_render"), mock.patch.object(pipeline.providers, "get", lambda k, c, x: Stub()), contextlib.redirect_stdout(io.StringIO()):
            pipeline.do_ideas(run); self.assertNotIn("recommended", run.out("ideas"))
            sc = {"hooks": run.out("ideas")["hooks"]}; self.assertEqual(pipeline.recommended_hook(sc, run.out("ideas")), "A")
            self.assertEqual(pipeline.recommended_hook(sc, {"recommended": "Z"}), "A"); self.assertEqual(pipeline.recommended_hook(sc, {"recommended": "c"}), "C")

    def test_without_autonomous_the_gate_waits_for_you(self):
        run = self.derived()
        with contextlib.redirect_stdout(io.StringIO()): pipeline.do_research(run, {})
        self.assertEqual(run.d["stages"]["approval"]["status"], "waiting"); self.assertTrue([e for e in run.d["events"] if e["need"] == "you"])
        self.assertNotIn("render", run.d["stages"])

    def test_cli_flag_sets_autonomous(self):
        rid = pipeline.new_derived_run(BRIEF, settings={"autonomous": False})
        with mock.patch.object(sys, "argv", ["pipeline", "autorun", "--run", rid, "--autonomous"]), mock.patch.object(pipeline, "finish_render"), \
             mock.patch.object(pipeline.providers, "get", lambda k, c, x: Stub()), contextlib.redirect_stdout(io.StringIO()):
            pipeline.main()
        run = pipeline.Run(rid); self.assertTrue(run.cfg["autonomous"]); self.assertEqual(run.out("approval")["by"], "autonomous")

    def test_stage_is_registered(self): self.assertIn("autorun", pipeline.STAGES)


class ProfileFromNiche(Base):
    def test_created_index_first_and_listed(self):
        pid, created = profiles.ensure_from_niche("Bee science", {"tagline": "bees, explained", "audience": "gardeners", "rules": ["Name the study."], "banned": ["miracle"]})
        self.assertEqual((pid, created), ("bee-science", True))
        p = json.load(open(os.path.join(self.pdir, "bee-science.json")))
        self.assertEqual((p["id"], p["name"], p["tagline"], p["rules"], p["banned"]), ("bee-science", "Bee Science", "bees, explained", ["Name the study."], ["miracle"]))
        self.assertRegex(p["accent"], r"^#[0-9a-f]{6}$"); self.assertEqual(p["accent"], profiles.accent_for("bee-science"))
        idx = json.load(open(os.path.join(self.pdir, "index.json"))); self.assertIn({"id": "bee-science", "name": "Bee Science"}, idx["profiles"]); self.assertEqual(idx["default"], "cellshock")
        b = profiles.brand(profiles.load("bee-science")); self.assertEqual(b["name"], "Bee Science")

    def test_generic_rules_without_a_report_and_deterministic_accent(self):
        profiles.ensure_from_niche("urban gardening"); p = json.load(open(os.path.join(self.pdir, "urban-gardening.json")))
        self.assertTrue(p["rules"]); self.assertEqual(p["tagline"], "urban gardening, explained"); self.assertEqual(profiles.accent_for("urban-gardening"), p["accent"])
        self.assertNotEqual(profiles.accent_for("a"), profiles.accent_for("b"))

    def test_existing_profile_is_reused_never_overwritten(self):
        before = open(os.path.join(self.pdir, "cellshock.json")).read(); idx = open(os.path.join(self.pdir, "index.json")).read()
        self.assertEqual(profiles.ensure_from_niche("Cellshock", {"tagline": "NEW"}), ("cellshock", False))
        self.assertEqual(open(os.path.join(self.pdir, "cellshock.json")).read(), before); self.assertEqual(open(os.path.join(self.pdir, "index.json")).read(), idx)

    def test_rollback_when_the_profile_write_fails(self):
        idx = open(os.path.join(self.pdir, "index.json")).read(); real = profiles._write_atomic
        def boom(path, text):
            if path.endswith("bee-science.json"): raise OSError("disk full")
            return real(path, text)
        with mock.patch.object(profiles, "_write_atomic", boom), self.assertRaises(OSError): profiles.ensure_from_niche("Bee science")
        self.assertEqual(open(os.path.join(self.pdir, "index.json")).read(), idx); self.assertFalse(os.path.exists(os.path.join(self.pdir, "bee-science.json")))

    def test_bad_niche(self):
        with self.assertRaises(ValueError): profiles.ensure_from_niche("!!!")

    def test_derived_run_uses_the_new_profile_and_an_existing_one_is_reused(self):
        run = self.derived(); self.assertEqual(run.d["profileId"], "bee-science"); self.assertEqual(run.brand["tagline"], "bees, explained")
        again = pipeline.Run(pipeline.new_derived_run(BRIEF, {"tagline": "OTHER"})); self.assertEqual(again.brand["tagline"], "bees, explained")
        self.assertEqual(sum(1 for e in json.load(open(os.path.join(self.pdir, "index.json")))["profiles"] if e["id"] == "bee-science"), 1)


if __name__ == "__main__":
    unittest.main()
