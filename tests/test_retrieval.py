"""Clip scoring against shot targets. Run: python -m unittest discover -s tests
Pure logic is unit-tested; the media path runs on small clips generated with ffmpeg and a colour-based stand-in for CLIP."""
import json, os, shutil, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import retrieval as R, pipeline, providers  # noqa: E402

COLOURS = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220), "yellow": (230, 220, 30), "magenta": (220, 30, 220),
           "cyan": (30, 220, 220), "orange": (240, 140, 20), "purple": (110, 30, 200)}


class ColourEmbedder:
    """Stand-in for CLIP: a text is the colour it names, an image is its mean colour (both centred, so grey is 'nothing')."""
    name = "test:colour"
    def _c(self, rgb): m = sum(rgb) / 3.0; return [v - m for v in rgb]
    def texts(self, items): return [self._c(next((c for n, c in COLOURS.items() if n in t.split()), (128, 128, 128))) for t in items]
    def images(self, frames): return [self._c(f.convert("RGB").resize((1, 1)).getpixel((0, 0))) for f in frames]


class Logic(unittest.TestCase):
    def test_target_rules(self):
        t = R.clean_target("Cell Shock presents: a gloved hand holding the small tube of blood, in a very bright modern lab today", ["Cell Shock"])
        self.assertLessEqual(len(t.split()), 12); self.assertNotIn("cell", t.split()); self.assertNotIn("shock", t.split()); self.assertIn("gloved hand", t)

    def test_migration_from_screen_then_query(self):
        self.assertEqual(R.derive_target({"screen": "Petri dish, close up", "shot": {"query": "x"}}), "petri dish close up")
        self.assertEqual(R.derive_target({"shot": {"query": "cells dividing microscope"}}), "cells dividing microscope")
        self.assertEqual(R.derive_target({"target": "kept as is", "screen": "other"}), "kept as is")
        self.assertEqual(R.ensure_targets([{"text": "A line."}])[0]["target"], "a line")

    def test_percentile_matches_numpy_default(self):
        self.assertAlmostEqual(R.percentile([1, 2, 3, 4, 5], 10), 1.4); self.assertAlmostEqual(R.percentile([10, 20], 50), 15); self.assertIsNone(R.percentile([], 10))

    def test_hard_rejects(self):
        ok = {"duration": 3, "motion": .05, "frame": object()}
        self.assertIsNone(R.hard_reject(ok, .01))
        self.assertEqual(R.hard_reject(dict(ok, duration=1.19), .01), "short")
        self.assertEqual(R.hard_reject(dict(ok, motion=.001), .01), "static")
        self.assertIsNone(R.hard_reject(dict(ok, motion=None), .01))            # motion unknown (thumbnail only): not rejected
        self.assertEqual(R.hard_reject({"duration": 3, "motion": .5, "frame": None}, .01), "unreadable")
        self.assertAlmostEqual(R.motion_floor([{"motion": m} for m in (0, .1, .2, .3, .4, None)]), .08)

    def test_choose_never_reuses(self):
        c = [{"id": "a", "score": .9}, {"id": "b", "score": .8}, {"id": "c", "score": .99, "rejected": "static"}]
        self.assertEqual(R.choose(c, set())["id"], "a"); self.assertEqual(R.choose(c, {"a"})["id"], "b"); self.assertIsNone(R.choose(c, {"a", "b"}))

    def test_expand_query(self):
        q = R.expand_query("scientist in a lab holding a pill", tried={"scientist lab"})
        self.assertTrue(q and q != "scientist lab"); self.assertIn("researcher", q)

    def test_threshold_resolution(self):
        old = R.CALIBRATION; tmp = tempfile.mkdtemp(); R.CALIBRATION = os.path.join(tmp, "c.json")
        try:
            self.assertIsNone(R.threshold_for({}, "m"))                          # unset and not calibrated
            json.dump({"model": "m", "default": .21}, open(R.CALIBRATION, "w"))
            self.assertEqual(R.threshold_for({}, "m"), .21); self.assertIsNone(R.threshold_for({}, "other-model"))
            self.assertEqual(R.threshold_for({"clip_threshold": .3}, "m"), .3)   # the profile wins
        finally: R.CALIBRATION = old; shutil.rmtree(tmp)

    def test_calibration_sets_default_at_p10(self):
        from PIL import Image
        names = list(COLOURS); pairs = [{"clip": n, "target": f"{n} thing"} for n in names]
        def frame_of(p):   # each clip is its colour, pulled a different amount toward grey so scores differ
            k = names.index(p["clip"]); c = COLOURS[p["clip"]]; return Image.new("RGB", (8, 8), (c[0], c[1], min(255, c[2] + 12 * k)))
        res = R.calibrate(pairs, ColourEmbedder(), frame_of, out=None)
        self.assertEqual(res["matched"]["n"], 8)
        self.assertAlmostEqual(res["default"], round(R.percentile([r["score"] for r in res["pairs"]], 10), 4))
        self.assertLess(res["mismatched"]["p50"], res["default"])


class ProfileThreshold(unittest.TestCase):
    def test_profile_clip_threshold_overrides_the_calibrated_default(self):
        cal = R.calibrated(); model = cal["model"]
        self.assertEqual(R.threshold_for({"clip_threshold": 0.31}, model), 0.31)
        self.assertEqual(R.threshold_for({"clip_threshold": None}, model), cal["threshold"])
        self.assertEqual(R.threshold_for({}, model), cal["threshold"])        # the hand-set threshold wins over the p10 default when the file has one

    def test_cellshock_profile_uses_its_own_threshold(self):
        """profiles/cellshock.json sets clip_threshold 0.26 (biotech clips score lower): it wins over the calibrated default."""
        from engine import profiles
        cal = R.calibrated(); p = profiles.load("cellshock")
        self.assertEqual(p.get("clip_threshold"), 0.26); self.assertNotEqual(cal["default"], 0.26)
        self.assertEqual(R.threshold_for(p, cal["model"]), 0.26)
        self.assertEqual(R.threshold_for({k: v for k, v in p.items() if k != "clip_threshold"}, cal["model"]), cal["threshold"])


class Sources(unittest.TestCase):
    """Pexels first, Pixabay second, Internet Archive to fill; vertical clips first. The APIs are faked."""
    def setUp(self):
        from engine.providers.footage import stock
        self.stock = stock; self.calls = []; self.old = (stock._json, dict(os.environ))
        os.environ["PEXELS_API_KEY"] = "k"; os.environ["PIXABAY_API_KEY"] = "k"

    def tearDown(self):
        self.stock._json = self.old[0]; os.environ.clear(); os.environ.update(self.old[1])

    def test_defaults_put_pexels_first(self):
        p = providers.get("footage", {"provider": "stock"}, None)
        self.assertEqual([x.strip() for x in p.cfg["sources"].split(",")], ["pexels", "pixabay", "mixkit", "archive"])
        self.assertEqual(p.cfg["science_sources"], p.cfg["sources"])

    def test_pick_file_and_vertical_first(self):
        f = self.stock.pick_file([{"w": 540, "h": 960, "url": "a"}, {"w": 1080, "h": 1920, "url": "b"}, {"w": 2160, "h": 3840, "url": "c"}])
        self.assertEqual(f["url"], "b")                                              # smallest rendition that is still 1080 on its short side
        self.assertEqual(self.stock.pick_file([{"w": 640, "h": 360, "url": "a"}, {"w": 960, "h": 540, "url": "b"}])["url"], "b")
        self.assertIsNone(self.stock.pick_file([{"w": None, "h": 1, "url": "x"}]))
        self.assertEqual([c["id"] for c in self.stock.vertical_first([{"id": 1}, {"id": 2, "vertical": True}, {"id": 3}])], [2, 1, 3])

    def test_pexels_asks_for_portrait_first_then_fills(self):
        def fake(url, headers=None):
            self.calls.append(url); portrait = "orientation=portrait" in url
            vid = lambda i, w, h: {"id": i, "duration": 9, "url": f"https://pexels.test/{i}", "image": "t", "user": {"name": "u"}, "video_files": [{"width": w, "height": h, "link": f"f{i}"}]}
            return {"videos": [vid(1, 1080, 1920), vid(2, 1080, 1920)] if portrait else [vid(2, 1080, 1920), vid(3, 1920, 1080), vid(4, 1920, 1080)]}
        self.stock._json = fake
        out = providers.get("footage", {"provider": "stock"}, None).s_pexels("bee flower", 4)
        self.assertIn("orientation=portrait", self.calls[0]); self.assertNotIn("orientation", self.calls[1])
        self.assertEqual([c["id"] for c in out], ["px:1", "px:2", "px:3", "px:4"]); self.assertEqual([c["vertical"] for c in out], [True, True, False, False])
        self.assertEqual(out[0]["duration"], 9.0)

    def test_pixabay_sorts_vertical_first(self):
        hit = lambda i, w, h: {"id": i, "duration": 7, "tags": "t", "user": "u", "pageURL": "p", "videos": {"large": {"url": f"L{i}", "width": w, "height": h, "thumbnail": "th"}, "tiny": {"url": f"T{i}", "width": w // 4, "height": h // 4}}}
        self.stock._json = lambda url, headers=None: {"hits": [hit(1, 1920, 1080), hit(2, 1080, 1920), hit(3, 1920, 1080)]}
        out = providers.get("footage", {"provider": "stock"}, None).s_pixabay("bee", 3)
        self.assertEqual([c["id"] for c in out], ["pb:2", "pb:1", "pb:3"]); self.assertEqual(out[0]["fetch"], "L2")

    def test_no_key_means_the_source_is_skipped(self):
        del os.environ["PEXELS_API_KEY"]; del os.environ["PIXABAY_API_KEY"]
        p = providers.get("footage", {"provider": "stock"}, None)
        self.assertEqual((p.s_pexels("x", 3), p.s_pixabay("x", 3)), ([], []))


def make_clip(path, rgb, seconds=3.0, noise=60):
    c = "0x%02x%02x%02x" % rgb
    vf = f"noise=alls={noise}:allf=t" if noise else "null"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={c}:s=160x284:r=15:d={seconds}", "-vf", vf,
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path], check=True)


class TenBeatBrief(unittest.TestCase):
    """PASS scenario on fixtures: 10 beats, >= 80% above threshold, no clip reused, weak beats listed in QA, scores in the run record."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(); lib = os.path.join(cls.tmp, "lib"); os.makedirs(lib); cls.catalogue = []
        def add(name, rgb, **kw):
            p = os.path.join(lib, name + ".mp4"); make_clip(p, rgb, **kw)
            cls.catalogue.append({"id": "fx:" + name, "source": "Fixture", "title": name.replace("-", " "), "author": "test", "license": "CC0", "url": "file://" + p, "fetch": "file://" + p})
        for n, rgb in COLOURS.items(): add(f"{n}-one", rgb); add(f"{n}-two", tuple(min(255, v + 15) for v in rgb), noise=50)
        add("red-still", COLOURS["red"], noise=0)                 # does not move
        add("red-blip", COLOURS["red"], seconds=1.0)              # under 1.2 s
        for k in range(5): add(f"dull-{k}", (120 + k, 124, 128), noise=3)
        targets = ["red", "red", "green", "blue", "yellow", "magenta", "cyan", "orange", "purple"]
        cls.scenes = [{"text": f"Line {i}.", "target": f"{t} liquid swirling in a glass"} for i, t in enumerate(targets)] + [{"text": "Line 9.", "shot": {"query": "zebra running"}}]
        R.ensure_targets(cls.scenes)
        p = providers.get("footage", {"provider": "stock", "candidates": 12}, None)
        def fake_source(q, n):
            hit = [c for c in cls.catalogue if any(w in c["title"].split() for w in q.split())]
            return (hit + [c for c in cls.catalogue if c not in hit])[:n]
        p.s_wikimedia = fake_source; p.cfg["sources"] = p.cfg["science_sources"] = "wikimedia"
        cls.work = os.path.join(cls.tmp, "work"); os.makedirs(cls.work)
        cls.credits = p.find(cls.scenes, [2.0] * 10, cls.work, log=lambda m: None, threshold=0.9, embedder=ColourEmbedder())
        cls.ret = p.retrieval; cls.pool = p.pool

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp)

    def test_migrated_target(self): self.assertEqual(self.scenes[9]["target"], "zebra running")

    def test_primary_source_first_then_fallbacks_fill_the_pool(self):
        p = providers.get("footage", {"provider": "stock", "candidates": 12}, None); cat = self.catalogue
        tag = lambda cs, name: [dict(c, id=f"{name}:{c['id']}", source=name) for c in cs]
        p.s_pexels = lambda q, n: tag(cat[:5], "Pexels")[:n]; p.s_pixabay = lambda q, n: tag(cat[5:9], "Pixabay")[:n]; p.s_mixkit = lambda q, n: []; p.s_archive = lambda q, n: tag(cat[9:], "Internet Archive")[:n]
        work = os.path.join(self.tmp, "order"); os.makedirs(work)
        p.find([dict(self.scenes[0])], [2.0], work, log=lambda m: None, threshold=None, embedder=ColourEmbedder())
        src = [c["source"] for c in p.retrieval["0"]["candidates"]]
        self.assertEqual(src, ["Pexels"] * 5 + ["Pixabay"] * 4 + ["Internet Archive"] * 3)

    def test_twelve_candidates_scored_per_beat(self):
        for b in map(str, range(9)):
            self.assertEqual(len([c for c in self.ret[b]["candidates"] if c["query"] == self.ret[b]["query"]]), 12, b)
            self.assertTrue(all(c["score"] is not None or c["rejected"] for c in self.ret[b]["candidates"]))

    def test_eighty_percent_above_threshold(self):
        s = R.summary(self.ret)
        self.assertEqual(s["beats"], 10); self.assertGreaterEqual(s["share"], 0.8); self.assertEqual(s["weak"], ["9"])

    def test_no_clip_used_twice(self):
        ids = [r["chosen"] for r in self.ret.values()]
        self.assertEqual(len(ids), len(set(ids))); self.assertEqual(R.summary(self.ret)["reused"], 0)
        self.assertEqual({self.ret["0"]["chosen"], self.ret["1"]["chosen"]}, {"fx:red-one", "fx:red-two"})   # two beats, same target, two clips

    def test_hard_rejects_recorded(self):
        by = {c["id"]: c for c in self.ret["0"]["candidates"]}
        self.assertEqual(by["fx:red-still"]["rejected"], "static"); self.assertEqual(by["fx:red-blip"]["rejected"], "short")
        self.assertIsNone(by["fx:red-still"]["score"])

    def test_weak_beat_retried_kept_and_listed_in_qa(self):
        r = self.ret["9"]
        self.assertTrue(r["weak"]); self.assertTrue(r["retry_query"]); self.assertIsNone(r["chosen"]); self.assertIsNone(r["score"]); self.assertLess(r["best_score"], 0.9)
        self.assertEqual(r["weak_reason"], "no clip at threshold")
        self.assertFalse(os.path.exists(f"{self.work}/clips/09.mp4"))                     # was: the weak best clip was still used; now no clip under the threshold is cut
        qa = R.qa_check(self.ret)
        self.assertFalse(qa["pass"]); self.assertEqual(qa["level"], "warning"); self.assertEqual(qa["weak"], [9]); self.assertIn("beat 10", qa["detail"]); self.assertIn("no clip at threshold", qa["detail"])

    def test_every_beat_at_threshold_has_a_cut_clip(self):
        for i in range(9):                                                                # beat 9 (zebra) has no clip at the threshold: no cut
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0", f"{self.work}/clips/{i:02d}.mp4"], capture_output=True, text=True).stdout.split()
            self.assertEqual(out[0], "480,854"); self.assertAlmostEqual(float(out[1]), 2.6, delta=0.15)   # 160 px wide fixtures: the 480-wide floor
        self.assertEqual(len(self.credits), 9); self.assertEqual(sorted(c["scene"] for c in self.credits), list(range(9)))

    def test_beat_n_renders_the_candidate_chosen_for_beat_n(self):
        """The renderer shows, in scene n, the clip that retrieval chose for beat n: checked on the cut file and on the composed frame."""
        from engine.reel import render as RR
        from engine import profiles
        words = [[{"word": "Line", "start": 0.0, "end": 0.5}] for _ in range(10)]
        reel = RR.Reel(self.work, self.scenes, words, [2.0] * 10, profiles.brand(profiles.normalize({"id": "t", "name": "T"}, "t")), {"fps": 10, "captions": "minimal"}, None)
        self.assertEqual(sorted(reel.clips), list(range(9)))                              # beat 9 has no footage
        by_id = {c["id"]: c for c in self.catalogue}; mean = lambda im: im.convert("RGB").resize((1, 1)).getpixel((0, 0))
        near = lambda rgb, table: min(table, key=lambda k: sum((a - b) ** 2 for a, b in zip(rgb, table[k])))
        source = {cid: mean(R.probe(c["fetch"])["frame"]) for cid, c in by_id.items()}
        chosen = [self.ret[str(i)]["chosen"] for i in range(9)]
        for i in range(9):
            self.assertEqual(reel.clips[i], f"{self.work}/clips/{i:02d}.mp4")
            self.assertEqual(self.credits[i]["scene"], i); self.assertEqual(self.credits[i]["url"], by_id[chosen[i]]["url"])
            frames = reel._load_clip(reel.clips[i]); got = mean(frames[len(frames) // 2])
            self.assertLess(max(abs(a - b) for a, b in zip(got, source[chosen[i]])), 12, f"scene {i} file is not {chosen[i]}")
            reel.clip_frame = frames[len(frames) // 2]
            shown = mean(reel.frame(i, 1.0).crop((340, 500, 740, 900))); reel.clip_frame = None
            colours = {self.ret[str(k)]["chosen"]: source[self.ret[str(k)]["chosen"]] for k in range(9) if not chosen[k].endswith("-two")}
            if chosen[i] in colours: self.assertEqual(near(shown, colours), chosen[i], f"scene {i} shows {near(shown, colours)}")

    def test_candidate_pool_is_kept_with_embeddings(self):
        self.assertEqual(self.pool["model"], "test:colour"); self.assertEqual(sorted(self.pool["beats"], key=int), [str(i) for i in range(10)])
        b0 = self.pool["beats"]["0"]; self.assertEqual(b0["target"], self.ret["0"]["target"]); self.assertGreaterEqual(len(b0["candidates"]), 12)
        for c in b0["candidates"]:
            self.assertTrue(c["fetch"] and c["id"] and c["duration"] is not None)
            self.assertEqual(c["vec"] is None, bool(c["rejected"]))               # every scored clip carries its embedding
        json.dumps(self.pool)

    def test_rescore_from_the_pool_without_fetching(self):
        again = R.rescore(self.pool, ColourEmbedder(), 0.9, previous=self.ret)    # no search, no probe, no download: only the pool
        self.assertEqual({b: r["chosen"] for b, r in again.items()}, {b: r["chosen"] for b, r in self.ret.items()})
        self.assertEqual([again[b]["score"] for b in again], [self.ret[b]["score"] for b in again])
        self.assertFalse(any(r["changed"] for r in again.values())); self.assertTrue(all(r["rescored"] for r in again.values()))
        self.assertTrue(any(c.get("reframe") for c in again["0"]["candidates"]))  # what was recorded about the cut is carried over
        new = R.rescore(self.pool, ColourEmbedder(), 0.5, targets={"9": "purple liquid in a glass"}, previous=self.ret)
        self.assertFalse(new["9"]["weak"]); self.assertTrue(new["9"]["changed"])              # better wording gives beat 9 a clip at the threshold (it had none); rescore applies the same gate
        ids = [r["chosen"] for r in new.values()]; self.assertEqual(len(ids), len(set(ids)))   # still no clip used twice
        looser = R.rescore(self.pool, ColourEmbedder(), 0.0); self.assertEqual(R.summary(looser)["weak"], [])

        class Other(ColourEmbedder): name = "another-model"
        with self.assertRaises(SystemExit): R.rescore(self.pool, Other(), 0.9)

    def test_pool_is_saved_beside_the_run_record(self):
        old = (pipeline.RUNS, pipeline.WORK); pipeline.RUNS, pipeline.WORK = os.path.join(self.tmp, "runs3"), os.path.join(self.tmp, "w3")
        try:
            run = pipeline.Run("run-951", create=True); v = {"name": "run-951-v1"}
            pipeline.save_retrieval(run, v, self.ret, self.pool)
            saved = json.load(open(run.path)); pool = json.load(open(os.path.join(run.dir, "pool.json")))
            self.assertEqual(saved["retrieval_pool"]["file"], "pool.json"); self.assertEqual(saved["retrieval_pool"]["candidates"], sum(len(b["candidates"]) for b in pool["beats"].values()))
            self.assertNotIn("vec", json.dumps(saved["retrieval"]))                # embeddings stay out of run.json, which Studio loads
            self.assertLess(os.path.getsize(run.path), 300_000)
        finally: pipeline.RUNS, pipeline.WORK = old

    def test_scores_written_to_run_record(self):
        old = (pipeline.RUNS, pipeline.WORK); pipeline.RUNS, pipeline.WORK = os.path.join(self.tmp, "runs"), os.path.join(self.tmp, "w2")
        try:
            run = pipeline.Run("run-950", create=True); v = {}
            pipeline.save_retrieval(run, v, self.ret)
            saved = json.load(open(run.path))
            self.assertEqual(len(saved["retrieval"]), 10); self.assertIn("score", saved["retrieval"]["3"]["candidates"][0]); self.assertEqual(v["retrieval"]["weak"], ["9"])
        finally: pipeline.RUNS, pipeline.WORK = old


if __name__ == "__main__":
    unittest.main()
