"""Multi-profile support. Run: python -m unittest discover -s tests"""
import json, os, re, shutil, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import profiles, pipeline  # noqa: E402
from engine.agents import writers      # noqa: E402

DENTAL = {"id": "test-dental", "name": "Test Dental", "niche": "dental health", "audience": "adults who dread the dentist",
          "tagline": "your smile, explained", "accent": "#e11d48", "rules": ["Never give medical advice.", "Name the study."],
          "banned": ["painless"], "voice": "am_michael"}


class Temp(unittest.TestCase):
    """A throwaway profiles/ folder (copy of the real one) and runs/ folder."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pdir = os.path.join(self.tmp, "profiles"); shutil.copytree(os.path.join(ROOT, "profiles"), self.pdir)
        json.dump(DENTAL, open(os.path.join(self.pdir, "test-dental.json"), "w"))
        idx = json.load(open(os.path.join(self.pdir, "index.json"))); idx["profiles"].append({"id": "test-dental", "name": "Test Dental"})
        json.dump(idx, open(os.path.join(self.pdir, "index.json"), "w"))
        self._old = (profiles.DIR, pipeline.RUNS, pipeline.WORK)
        profiles.DIR = self.pdir; pipeline.RUNS = os.path.join(self.tmp, "runs"); pipeline.WORK = os.path.join(self.tmp, "work")

    def tearDown(self):
        profiles.DIR, pipeline.RUNS, pipeline.WORK = self._old; shutil.rmtree(self.tmp)


class ProfileLogic(Temp):
    def test_default_and_fallbacks(self):
        self.assertEqual(profiles.load(None)["id"], "cellshock")
        self.assertEqual(profiles.load("does-not-exist")["id"], "cellshock")
        self.assertEqual(profiles.load("../studio")["id"], "cellshock")   # unsafe id never reaches the filesystem
        self.assertEqual(profiles.load("test-dental")["name"], "Test Dental")

    def test_cellshock_migrated(self):
        p = profiles.load("cellshock")
        self.assertEqual(p["tagline"], "biotech that sounds made up")
        self.assertEqual(p["banned"], ["cure", "miracle", "breakthrough"])
        self.assertIn("Name the journal.", p["rules"])

    def test_brand_carries_rules_niche_audience_banned(self):
        b = profiles.brand(profiles.load("test-dental"))
        for s in ("Never give medical advice.", "dental health", "adults who dread the dentist", "painless"):
            self.assertIn(s, b["rules"])
        self.assertEqual((b["name"], b["tagline"], b["accent"], b["profileId"]), ("Test Dental", "your smile, explained", "#e11d48", "test-dental"))

    def test_rules_string_is_split(self):
        self.assertEqual(profiles.normalize({"rules": "One. Two!"}, "x")["rules"], ["One.", "Two!"])

    def test_voice(self):
        p = profiles.load("test-dental")
        self.assertEqual(profiles.apply_voice({"voice": {"provider": "kokoro", "voice": "af_heart", "speed": 1}}, p)["voice"], {"provider": "kokoro", "voice": "am_michael", "speed": 1})
        self.assertEqual(profiles.apply_voice({"voice": {"provider": "piper", "voice": "x"}}, p)["voice"]["voice"], "x")   # bare id is Kokoro-only

    def test_old_run_without_profile_id(self):
        d = os.path.join(pipeline.RUNS, "run-900"); os.makedirs(d)
        json.dump({"id": "run-900", "brand": "Old", "settings": {"brand": {"name": "Old"}, "render": {}}, "stages": {}, "events": []}, open(os.path.join(d, "run.json"), "w"))
        run = pipeline.Run("run-900")
        self.assertEqual(run.brand["profileId"], "cellshock"); self.assertEqual(run.brand["name"], profiles.load("cellshock")["name"])


class FakeBrain:
    def __init__(self): self.prompts = []
    def ask_json(self, system, prompt, role="writer", **kw):
        self.prompts.append(system + "\n" + prompt)
        if "Vera" in system: return {"lines": []}
        lines = ["Most adults skip the dentist every single year.", "A new study tracked enamel in volunteers.",
                 "Enamel scored five on the hardness scale.", "But enamel cannot grow back once lost.",
                 "Brushing twice a day slowed the loss.", "Fluoride helped the most in the trial.",
                 "So skipping the dentist costs more than time."]
        vis = ["icon", "stat", "bar_compare", "flow", "icon_row", "compare_table", "timeline"]
        return {"scenes": [{"text": t, "header": "H", "visual": [{"type": v, "cue": 0.1}]} for t, v in zip(lines, vis)]}


class PassScenario(Temp):
    """PASS: a run on 'Test Dental' carries its tagline, accent and rules into the script stage and the render settings."""
    def test_profile_reaches_script_and_render(self):
        run = pipeline.Run("run-901", create=True, topic=None, settings={"render": {"format": "infographic"}}, profile_id="test-dental")
        self.assertEqual(run.d["profileId"], "test-dental"); self.assertNotIn("brand", run.cfg)
        self.assertEqual(run.cfg["voice"]["voice"], "am_michael")
        run.stage("research", "done", {"picked": {"title": "Enamel study", "source": "J Dent", "facts": [{"fact": "enamel 5", "quote": "5"}]}})
        run.stage("ideas", "done", {"hooks": [{"id": "A", "text": "Most adults skip the dentist"}], "angle": "x"})
        fake = FakeBrain(); old = pipeline.brain; pipeline.brain = lambda r: fake
        try: pipeline.do_script(run, {})
        finally: pipeline.brain = old
        writer_prompt = fake.prompts[0]
        for s in ("Test Dental", "your smile, explained", "Never give medical advice.", "Name the study.", "painless"):
            self.assertIn(s, writer_prompt)
        self.assertNotIn("Cell Shock", writer_prompt)
        out = run.out("script")["profile"]
        self.assertEqual((out["tagline"], out["accent"], out["rules_list"]), ("your smile, explained", "#e11d48", DENTAL["rules"]))
        spec = pipeline.render_spec(run, [])
        self.assertEqual((spec["brand"], spec["tagline"], spec["accent"]), ("Test Dental", "your smile, explained", "#e11d48"))


class NoHardcodedBrand(unittest.TestCase):
    def test_grep(self):
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        hits = []
        for f in files:
            if f.startswith(("profiles/", "runs/", "tests/")) or not f.endswith((".py", ".js", ".html", ".json", ".yaml", ".yml", ".md", ".ps1", ".sh")): continue
            for n, line in enumerate(open(os.path.join(ROOT, f), encoding="utf-8", errors="ignore"), 1):
                if "CellShock Grabber" in line: continue   # Windows scheduled-task id on the user's PC; renaming it would leave a duplicate task running
                if re.search(r"Cell ?Shock|CELL SHOCK", line): hits.append(f"{f}:{n}: {line.strip()[:80]}")
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
