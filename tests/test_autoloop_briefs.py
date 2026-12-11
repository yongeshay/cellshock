"""engine/autoloop/briefs: scoring, selection, runs. No network, no models. Run: python -m unittest tests.test_autoloop_briefs"""
import io, contextlib, json, os, shutil, tempfile, unittest

from engine import pipeline, profiles
from engine.autoloop import briefs as BR

FX = os.path.join(os.path.dirname(__file__), "fixtures", "autoloop", "briefs")


def brief(niche, hook, angle=None, n=3):
    return {"angle": angle or f"angle {hook}", "hook": hook, "niche": niche, "why_viral": "w", "beats": ["a", "b", "c"], "source_urls": [],
            "scenes": [{"text": f"line {i}", "target": "a bee on a flower", "subject": "bee", "shot": {"query": "bee", "alts": [], "science": False}} for i in range(n)]}


def td(h, niche, vr, nf, hook=None, angle=None, **kw):
    d = {"hash": h, "niche": niche, "velocity_ratio": vr, "niche_fit": nf, "reusable_brief": brief(niche, hook or f"unique hook number {h} xq{h}", angle)}
    d.update(kw); return d


class BriefsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.root = os.path.join(self.tmp, "repo")
        self.old = (pipeline.RUNS, pipeline.WORK, profiles.DIR)
        pipeline.RUNS, pipeline.WORK = os.path.join(self.tmp, "runs"), os.path.join(self.tmp, "work")
        profiles.DIR = os.path.join(self.tmp, "profiles"); os.makedirs(profiles.DIR)
        shutil.copy(os.path.join(self.old[2], "index.json"), profiles.DIR) if os.path.exists(os.path.join(self.old[2], "index.json")) else None
        self.addCleanup(self.cleanup)

    def cleanup(self):
        pipeline.RUNS, pipeline.WORK, profiles.DIR = self.old; shutil.rmtree(self.tmp)

    def write_td(self, d):
        p = os.path.join(self.root, "data", "autoloop", "teardowns"); os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, d["hash"] + ".json"), "w") as fh: json.dump(d, fh)

    def write_niches(self, slugs, with_reports=True):
        base = os.path.join(self.root, "data", "autoloop"); os.makedirs(os.path.join(base, "niches"), exist_ok=True)
        rows = [{"slug": s, "name": s.replace("-", " ").title(), "audience": {"estimated_total": 1234567}} for s in slugs]
        json.dump({"niches": rows}, open(os.path.join(base, "niches.json"), "w"))
        if with_reports:
            for r in rows: json.dump(r, open(os.path.join(base, "niches", r["slug"] + ".json"), "w"))

    def run_(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()): return BR.run(root=self.root, **kw)

    def test_scoring(self):
        self.assertAlmostEqual(BR.score_of({"velocity_ratio": 4, "niche_fit": 0.5}), 2.0)
        self.assertAlmostEqual(BR.score_of({"velocity_ratio": 4, "niche_fit": 7}), 4.0)     # clamped to 1
        self.assertAlmostEqual(BR.score_of({"velocity_ratio": 4, "niche_fit": -1}), 0.0)
        self.assertAlmostEqual(BR.score_of({"velocity_ratio": 4}), 2.0)                     # missing fit -> 0.5
        self.assertEqual(BR.score_of({"niche_fit": 1}), 0.0)                                # missing ratio -> 0

    def test_rank_and_failed_ignored(self):
        for d in (td("a", "bees", 2, 1), td("b", "bees", 10, 0.5), td("c", "bees", 99, 1, error="boom"), td("d", "bees", 50, 1)):
            self.write_td(d)
        bad = td("e", "bees", 80, 1); bad["reusable_brief"] = {"hook": "", "scenes": []}; self.write_td(bad)
        nob = td("f", "bees", 80, 1); del nob["reusable_brief"]; self.write_td(nob)
        out = self.run_(top=10, dry=True)
        self.assertEqual([o["hash"] for o in out], ["d", "b", "a"]); self.assertEqual([o["rank"] for o in out], [1, 2, 3])
        self.assertAlmostEqual(out[1]["score"], 5.0)

    def test_niche_restriction(self):
        self.write_niches(["bees", "ants", "owls", "fish"])
        for i, n in enumerate(["bees", "ants", "owls", "fish"]): self.write_td(td(f"h{i}", n, 10 - i, 1))
        self.assertEqual({o["niche"] for o in self.run_(dry=True)}, {"bees", "ants", "owls"})          # default: top 3 of niches.json
        self.assertEqual([o["niche"] for o in self.run_(dry=True, niches=["fish"])], ["fish"])

    def test_per_niche_cap(self):
        for i in range(30): self.write_td(td(f"x{i:02d}", "bees", 100 - i, 1))
        for i in range(10): self.write_td(td(f"y{i:02d}", "ants", 10 - i * 0.1, 1))
        for i in range(10): self.write_td(td(f"z{i:02d}", "owls", 5 - i * 0.1, 1))
        out = self.run_(top=25, dry=True, niches=["bees", "ants", "owls"])
        self.assertEqual(len(out), 25); per = {}
        for o in out: per[o["niche"]] = per.get(o["niche"], 0) + 1
        self.assertEqual(per["bees"], 10)                                                             # ceil(25/3)+1
        # with two niches there is no cap
        self.assertEqual(sum(o["niche"] == "bees" for o in self.run_(top=25, dry=True, niches=["bees", "ants"])), 25)

    def test_duplicates(self):
        self.write_td(td("a", "bees", 10, 1, hook="Bees can count to four", angle="counting"))
        self.write_td(td("b", "bees", 9, 1, hook="BEES can count, to four!", angle="other"))             # same hook after normalising
        self.write_td(td("c", "bees", 8, 1, hook="Totally different words here today", angle=" Counting "))  # same angle
        self.write_td(td("d", "bees", 7, 1, hook="bees can count to four apparently", angle="third"))     # >60% overlap
        self.write_td(td("e", "bees", 6, 1, hook="Hive cooling is wild", angle="cooling"))
        out = self.run_(dry=True)
        self.assertEqual([o["hash"] for o in out], ["a", "e"])

    def test_dups_counted_and_top_cut_shortfall(self):
        self.write_niches(["bees"])
        for i in range(4): self.write_td(td(f"h{i}", "bees", 10 - i, 1))
        self.write_td(td("dup", "bees", 1, 1, hook="unique hook number h0 xqh0", angle="z"))
        out = self.run_(top=3); self.assertEqual(len(out), 3)
        doc = json.load(open(os.path.join(self.root, "data", "autoloop", "briefs.json"))); self.assertEqual(doc["shortfall"], 0)
        out = self.run_(top=25); doc = json.load(open(os.path.join(self.root, "data", "autoloop", "briefs.json")))
        self.assertEqual((len(out), doc["shortfall"], doc["dropped_duplicates"]), (4, 21, 1))

    def test_mapping(self):
        m = BR.map_niche_report({"name": "Bee Science", "audience": {"estimated_total": 1234567}}, "bee-science")
        self.assertEqual(set(m), {"name", "tagline", "audience", "rules", "banned", "voice"})
        self.assertEqual((m["name"], m["tagline"], m["banned"], m["voice"]), ("Bee Science", "Bee Science, explained", [], BR.house_voice()))
        self.assertNotEqual(m["voice"], "neutral"); self.assertEqual(m["voice"], "af_heart")
        self.assertIn("1,234,567", m["audience"]); self.assertEqual(m["rules"][-1], f"Write for {m['audience']}.")
        e = BR.map_niche_report({}, "owl-facts"); self.assertEqual((e["name"], e["audience"]), ("Owl Facts", "Owl Facts viewers"))
        p = profiles.from_niche("bee-science", m); self.assertEqual((p["name"], p["tagline"], p["audience"]), ("Bee Science", "Bee Science, explained", m["audience"]))

    def test_runs_written(self):
        self.write_niches(["bees", "ants"])
        self.write_td(td("a", "bees", 10, 1)); self.write_td(td("b", "ants", 5, 1))
        out = self.run_(top=5)
        self.assertEqual([o["run_id"] for o in out], ["run-001", "run-002"])
        d = json.load(open(os.path.join(pipeline.RUNS, "run-001", "run.json")))
        self.assertEqual(d["brief_source"] if "brief_source" in d else d["settings"]["brief_source"], "derived")
        self.assertTrue(d.get("autonomous") or d["settings"].get("autonomous"))
        self.assertEqual(d["autoloop"], {"hash": "a", "score": 10.0, "rank": 1, "niche": "bees"}); self.assertEqual(d["stages"], {})
        self.assertEqual(d["niche_report"]["name"], "Bees")
        doc = json.load(open(os.path.join(self.root, "data", "autoloop", "briefs.json")))
        self.assertEqual(set(doc), {"t", "top", "selected", "shortfall", "per_niche", "dropped_duplicates"})
        self.assertEqual((doc["top"], doc["per_niche"], doc["selected"][0]["run_id"]), (5, {"bees": 1, "ants": 1}, "run-001"))

    def test_dry_writes_nothing(self):
        self.write_td(td("a", "bees", 10, 1))
        out = self.run_(dry=True)
        self.assertEqual(out[0]["run_id"], None)
        self.assertFalse(os.path.exists(pipeline.RUNS) and os.listdir(pipeline.RUNS))
        self.assertFalse(os.path.exists(os.path.join(self.root, "data", "autoloop", "briefs.json")))


if __name__ == "__main__": unittest.main()
