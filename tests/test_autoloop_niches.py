"""engine/autoloop: platforms (yt-dlp / Apify / Instagram web normalisation, rate limiter), niches (niches.txt, derivation, scoring), budget ledger. No network."""
import json, os, subprocess, tempfile, types, unittest, urllib.error, urllib.request
from unittest import mock

from engine.autoloop import platforms as P, niches as N, budget as B

FX = os.path.join(os.path.dirname(__file__), "fixtures", "autoloop")
def fx(name):
    with open(os.path.join(FX, name)) as fh: return fh.read()
def fxj(name): return json.loads(fx(name))
NOW = 1765100000 + 3600 * 10


def proc(stdout="", rc=0, stderr=""): return subprocess.CompletedProcess([], rc, stdout, stderr)


class FakeResp:
    def __init__(self, text): self.text = text
    def read(self): return self.text.encode()
    def __enter__(self): return self
    def __exit__(self, *a): return False


class PlatformsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, P, "limiter", P.limiter)
        P.limiter = P.RateLimiter(0, sleep=lambda s: None)

    def _ytdlp(self, flat, info):
        def run(cmd, **kw):
            return proc(json.dumps(flat if "--flat-playlist" in cmd else info))
        return mock.patch.object(P.subprocess, "run", side_effect=run)

    def test_youtube_normalisation_and_hashtag_url(self):
        with self._ytdlp(fxj("yt_flat.json"), fxj("yt_info.json")) as r:
            items, st = P.youtube_shorts("#fitness", 2)
        self.assertTrue(st["ok"]); self.assertEqual(st["count"], 2); self.assertEqual(st["platform"], "youtube")
        it = items[0]
        self.assertEqual((it["platform"], it["id"], it["followers"], it["views"], it["likes"], it["comments_count"]), ("youtube", "abc123", 25000, 120000, 9000, 300))
        self.assertEqual((it["upload_ts"], it["duration"], it["width"], it["height"], it["uploader_id"]), (1765000000, 34, 1080, 1920, "UC1"))
        self.assertEqual(it["tags"], ["fitness", "abs", "shorts"]); self.assertIsNone(it["music"])
        first = r.call_args_list[0][0][0]
        self.assertIn("https://www.youtube.com/hashtag/fitness/shorts", first); self.assertIn("--flat-playlist", first)
        self.assertIn("--skip-download", r.call_args_list[1][0][0])

    def test_youtube_search_query(self):
        with self._ytdlp(fxj("yt_flat.json"), fxj("yt_info.json")) as r:
            P.youtube_shorts("search:dog training", 3)
        self.assertIn("ytsearchdate3:dog training #shorts", r.call_args_list[0][0][0])

    def test_tiktok_normalisation_music_and_missing_followers(self):
        with self._ytdlp({"entries": [{"url": "https://www.tiktok.com/@dancer/video/7311"}]}, fxj("tiktok_info.json")) as r:
            items, st = P.tiktok_tag("#dance", 1)
        self.assertIn("https://www.tiktok.com/tag/dance", r.call_args_list[0][0][0])
        it = items[0]
        self.assertIsNone(it["followers"]); self.assertEqual(it["views"], 500000)
        self.assertEqual(it["music"], {"id": None, "title": "Cool Song", "artist": "Some Artist"}); self.assertTrue(st["ok"])

    def test_ytdlp_failures_degrade(self):
        for side, word in ((subprocess.TimeoutExpired("yt-dlp", 1), "timed out"), (OSError("nope"), "could not run")):
            with mock.patch.object(P.subprocess, "run", side_effect=side):
                items, st = P.tiktok_tag("x", 3)
            self.assertEqual(items, []); self.assertFalse(st["ok"]); self.assertIn(word, st["reason"])
        with mock.patch.object(P.subprocess, "run", return_value=proc("", 1, "ERROR: Unable to extract\nERROR: blocked")):
            items, st = P.youtube_shorts("x", 3)
        self.assertFalse(st["ok"]); self.assertIn("blocked", st["reason"]); self.assertEqual(st["count"], 0)

    def test_item_failure_is_skipped_and_counted(self):
        calls = {"n": 0}
        def run(cmd, **kw):
            if "--flat-playlist" in cmd: return proc(fx("yt_flat.json"))
            calls["n"] += 1
            return proc(fx("yt_info.json")) if calls["n"] == 1 else proc("", 1, "ERROR: private")
        with mock.patch.object(P.subprocess, "run", side_effect=run):
            items, st = P.youtube_shorts("fitness", 2)
        # changed: a failed per-item call now falls back to the flat entry (metadata_partial) instead of dropping the item
        self.assertEqual(len(items), 2); self.assertTrue(st["ok"]); self.assertIn("1 of 2", st["reason"]); self.assertIn("metadata_partial", st["reason"])
        self.assertNotIn("metadata_partial", items[0]); self.assertTrue(items[1]["metadata_partial"])

    def test_instagram_apify_path(self):
        seen = {}
        def uo(req, timeout=None):
            seen["url"], seen["body"] = req.full_url, json.loads(req.data)
            return FakeResp(fx("apify_items.json"))
        with mock.patch.dict(os.environ, {"APIFY_TOKEN": "tok123"}), mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            items, st = P.instagram_tag("#Fitness", 5)
        self.assertIn("apify~instagram-hashtag-scraper/run-sync-get-dataset-items", seen["url"]); self.assertEqual(seen["body"]["resultsLimit"], 5)
        self.assertEqual(len(items), 1); it = items[0]
        self.assertEqual((it["id"], it["uploader"], it["views"], it["likes"], it["duration"]), ("1", "lifter", 2000, 100, 20.5))
        self.assertEqual(it["music"], {"id": "99", "title": "S", "artist": "A"}); self.assertIsNone(it["followers"]); self.assertEqual(it["upload_ts"], 1796119200)
        self.assertTrue(st["ok"]); self.assertEqual(st["count"], 1)

    def test_instagram_apify_failure_falls_back_to_public_without_leaking_token(self):
        import urllib.error
        def uo(req, timeout=None):
            if "apify" in req.full_url: raise urllib.error.HTTPError(req.full_url, 402, "pay", {}, None)
            self.assertEqual(req.get_header("X-ig-app-id"), "936619743392459"); self.assertIn("Mozilla", req.get_header("User-agent"))
            self.assertIn("tag_name=fitness", req.full_url)
            return FakeResp(fx("ig_web_info.json"))
        with mock.patch.dict(os.environ, {"APIFY_TOKEN": "sekret"}), mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            items, st = P.instagram_tag("fitness", 5)
        self.assertTrue(st["ok"]); self.assertEqual(len(items), 1)   # the photo (media_type 1) is dropped
        it = items[0]; self.assertEqual((it["views"], it["followers"], it["uploader"]), (5000, 3000, "u1")); self.assertEqual(it["music"]["title"], "T")
        self.assertEqual(st["related_tags"], ["gym", "workout"]); self.assertIn("HTTP 402", st["reason"]); self.assertNotIn("sekret", json.dumps(st))

    def test_instagram_public_only_and_unsupported(self):
        env = {k: v for k, v in os.environ.items() if k != "APIFY_TOKEN"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(P.urllib.request, "urlopen", return_value=FakeResp(fx("ig_web_info.json"))):
            items, st = P.instagram_tag("fitness", 5)
        self.assertTrue(st["ok"]); self.assertIsNone(st["reason"])
        import urllib.error
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(P.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 401, "login", {}, None)):
            items, st = P.instagram_tag("fitness", 5)
        self.assertEqual(items, []); self.assertFalse(st["ok"]); self.assertIn("APIFY_TOKEN not set", st["reason"]); self.assertIn("HTTP 401", st["reason"])
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(P.urllib.request, "urlopen", return_value=FakeResp('{"status":"fail"}')):
            items, st = P.instagram_tag("fitness", 5)
        self.assertFalse(st["ok"]); self.assertIn("login wall", st["reason"])

    def test_rate_limiter_spacing(self):
        t = [100.0]; slept = []
        def sleep(s): slept.append(round(s, 3)); t[0] += s
        rl = P.RateLimiter(2.0, clock=lambda: t[0], sleep=sleep)
        self.assertEqual(rl.wait("youtube"), 0)             # first call never waits
        t[0] += 0.5; self.assertAlmostEqual(rl.wait("youtube"), 1.5)   # 0.5 s later: wait the remaining 1.5 s
        self.assertEqual(rl.wait("tiktok"), 0)              # platforms are independent
        t[0] += 5; self.assertEqual(rl.wait("youtube"), 0)  # already spaced
        rl.set_interval("tiktok", 10); self.assertAlmostEqual(rl.wait("tiktok"), 5.0)   # 5 s since its last call, gap now 10
        self.assertEqual(slept, [1.5, 5.0])

    def test_playstore_scan_with_stubs_and_failure(self):
        search = lambda kw, n_hits=30: [{"appId": "a.1"}, {"appId": "a.2", "minInstalls": 7}]
        app = lambda i: {"minInstalls": 1000}
        res, st = P.playstore_scan_status({"pets": "dog", "beauty": "makeup"}, 5, search, app)
        self.assertEqual(res["pets"], {"keyword": "dog", "apps": 2, "installs": 1007}); self.assertTrue(st["ok"]); self.assertEqual(st["count"], 2)
        def boom(*a, **k): raise OSError("blocked")
        res, st = P.playstore_scan_status({"a": "x", "b": "y", "c": "z"}, 5, boom, app)
        self.assertEqual(res, {}); self.assertFalse(st["ok"]); self.assertIn("blocked", st["reason"])
        self.assertEqual(P.playstore_scan({"a": "x"}, 5, boom, app), {})


def item(pl, i, views, followers, hours_ago, uploader=None, tags=None, music=None):
    return {"platform": pl, "id": str(i), "url": f"https://x/{pl}/{i}", "title": f"t{i}", "uploader": uploader or f"u{i}", "uploader_id": uploader or f"u{i}", "followers": followers,
            "views": views, "likes": None, "comments_count": None, "upload_ts": NOW - hours_ago * 3600, "duration": 10, "width": 1, "height": 1, "tags": tags or [], "music": music}


class ScoringTest(unittest.TestCase):
    def test_item_score_floors_and_median(self):
        self.assertAlmostEqual(N.item_score(item("youtube", 1, 100000, 50000, 10), NOW), 10000 / 50000)
        self.assertAlmostEqual(N.item_score(item("youtube", 2, 5000, 10, 5), NOW), 1000 / 1000)       # followers floored at 1000
        self.assertAlmostEqual(N.item_score(item("youtube", 3, 5000, None, 0.1), NOW), 5000 / 1000)    # age floored at 1 h, unknown followers = 1000
        self.assertIsNone(N.item_score({**item("youtube", 4, None, 5, 1)}, NOW))
        items = [item("youtube", 1, 100000, 50000, 10), item("youtube", 2, 5000, 10, 5), item("youtube", 3, 5000, None, 0.1), item("youtube", 4, None, 5, 1)]
        self.assertAlmostEqual(N.niche_score(items, NOW), 1.0)      # median of 0.2, 1.0, 5.0
        self.assertEqual(N.niche_score([], NOW), 0.0)

    def test_velocity_competition_and_samples(self):
        items = [item("youtube", 1, 10, 100, 0, "a"), item("youtube", 2, 10, 300, 24, "a"), item("youtube", 3, 10, 500, 48, "b"), item("tiktok", 4, 10, None, 3, "c")]
        pv = N.posting_velocity(items)
        self.assertEqual(pv["by_platform"], {"youtube": 1.5})          # 3 posts over 2 days; tiktok has one timestamp: no span
        self.assertEqual(N.competition(items), {"distinct_creators": 3, "median_followers": 400.0})   # a=300 (largest), b=500, c unknown
        s = N.sample_reels(items, NOW, 2); self.assertEqual(len(s), 2); self.assertGreaterEqual(s[0]["score"], s[1]["score"])
        self.assertEqual(set(s[0]), {"url", "platform", "views", "followers", "velocity", "score", "title"})

    def test_rank(self):
        self.assertEqual([r["name"] for r in N.rank([{"name": "a", "score": 1}, {"name": "b", "score": 3}, {"name": "c", "score": 2}])], ["b", "c", "a"])


class FakePlat:
    """Stub platforms module: youtube works, tiktok raises, instagram fails with a status."""
    PLAYSTORE_CATEGORIES = {"health & fitness": "workout fitness", "pets": "dog cat pet"}
    _status = staticmethod(P._status)
    def __init__(self): self.calls = []
    def playstore_scan_status(self):
        return ({"health & fitness": {"keyword": "workout fitness", "apps": 30, "installs": 5000}, "pets": {"keyword": "dog cat pet", "apps": 30, "installs": 100}}, P._status("playstore", True, None, 2))
    def youtube_shorts(self, q, n=10):
        self.calls.append(("yt", q))
        if "fitness" in q or q.startswith("#shorts") or q.strip("#") in ("abs", "gym", "legs"): tags, base = ["abs", "gym", "shorts", "fyp", "legs"], 100000
        else: tags, base = ["dogs", "puppy", "catlife"], 10
        return [item("youtube", f"{q}{k}", base, 1000, 10, f"c{q}{k}", tags) for k in range(3)], P._status("youtube", True, None, 3)
    def tiktok_tag(self, t, n=10):
        self.calls.append(("tt", t)); raise RuntimeError("blocked")
    def instagram_tag(self, t, n=10):
        self.calls.append(("ig", t)); return [], {**P._status("instagram", False, "APIFY_TOKEN not set; HTTP 401"), "related_tags": ["workout"]}


class NichesTest(unittest.TestCase):
    def test_parse_niches_txt(self):
        got = N.parse_niches_txt(os.path.join(FX, "niches.txt"))
        self.assertEqual(got, [{"name": "Home workouts", "hashtags": ["fitness", "homeworkout", "abs"]}, {"name": "Pet care", "hashtags": ["petcare"]},
                               {"name": "Budget tips", "hashtags": ["saving", "budget"]}])
        self.assertEqual(N.parse_niches_txt("/nonexistent/niches.txt"), [])

    def test_derivation_with_stub_classifier_and_platform_failures_recorded(self):
        fp = FakePlat(); asked = {}
        def classify(system, prompt):
            asked["prompt"] = prompt
            return {"niches": [{"name": "Gym basics", "category": "health & fitness", "hashtags": ["#Abs", "gym", "legs", "shorts"]}, {"name": "Dog life", "category": "pets", "hashtags": ["dogs"]}, {"name": "bogus", "category": "nope", "hashtags": ["a", "b", "c"]}]}
        with tempfile.TemporaryDirectory() as d:
            doc = N.niches(2, per_tag=2, per_seed=2, out_dir=d, niches_path="/nonexistent", classify=classify, plat=fp, now=NOW, ledger=B.Ledger(os.path.join(d, "l.json")))
            self.assertEqual(doc["source"], "derived"); self.assertTrue(doc["classify"]["used"])
            names = [r["name"] for r in doc["niches"]]
            self.assertEqual(names[0], "Gym basics")      # high views per hour vs 1000 followers outranks the 10-view dog niche
            self.assertEqual(doc["niches"][0]["hashtags"], ["abs", "gym", "legs", "shorts"])
            self.assertEqual(doc["niches"][1]["hashtags"][0], "dogs"); self.assertGreaterEqual(len(doc["niches"][1]["hashtags"]), 3)
            self.assertGreater(doc["niches"][0]["score"], doc["niches"][1]["score"])
            self.assertEqual(doc["niches"][0]["audience"]["playstore_installs_proxy"], 5000)
            ps = doc["platform_status"]
            self.assertTrue(ps["youtube"]["ok"]); self.assertFalse(ps["tiktok"]["ok"]); self.assertFalse(ps["instagram"]["ok"])
            self.assertIn("blocked", ps["tiktok"]["reasons"][0]); self.assertIn("HTTP 401", ps["instagram"]["reasons"][0])
            self.assertEqual(len(doc["niches"][0]["samples"]), 10 if doc["niches"][0]["sample_count"] >= 10 else doc["niches"][0]["sample_count"])
            for slug in ("gym-basics", "dog-life"): self.assertTrue(os.path.exists(os.path.join(d, "niches", slug + ".json")))
            self.assertEqual(json.load(open(os.path.join(d, "niches.json")))["niches"][0]["slug"], "gym-basics")
            self.assertIn("platform tiktok: FAILED", N.table(doc)); self.assertIn("Gym basics", N.table(doc))
        self.assertIn("health & fitness", asked["prompt"]); self.assertNotIn("shorts", json.loads(asked["prompt"].split("\n", 1)[1])["health & fitness"]["hashtags"])

    def test_derivation_falls_back_when_classifier_fails_or_budget_gone(self):
        for exc, word in ((SystemExit("ANTHROPIC_API_KEY is not set"), "classifier failed"), (B.BudgetExceeded("cap"), "budget")):
            def classify(s, p, exc=exc): raise exc
            with tempfile.TemporaryDirectory() as d:
                doc = N.niches(2, per_tag=1, per_seed=2, out_dir=d, niches_path="/nonexistent", classify=classify, plat=FakePlat(), now=NOW, write=False)
            self.assertFalse(doc["classify"]["used"]); self.assertIn(word, doc["classify"]["reason"])
            self.assertEqual(len(doc["niches"]), 2)    # deterministic fallback still gives candidates
            self.assertTrue(all(3 <= len(r["hashtags"]) <= 5 for r in doc["niches"]))
            self.assertNotIn("shorts", doc["niches"][0]["hashtags"])

    def test_niches_txt_wins_over_derivation(self):
        fp = FakePlat()
        with tempfile.TemporaryDirectory() as d:
            doc = N.niches(5, per_tag=1, out_dir=d, niches_path=os.path.join(FX, "niches.txt"), classify=None, plat=fp, now=NOW, write=False)
        self.assertEqual(doc["source"], "niches.txt"); self.assertEqual(len(doc["niches"]), 3)
        self.assertNotIn(("yt", "#shorts"), fp.calls)    # no seed discovery
        self.assertIn("health & fitness", [r["category"] for r in doc["niches"] if r["category"]])


class DiagnosticsAndFallbackTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, P, "limiter", P.limiter)
        P.limiter = P.RateLimiter(0, sleep=lambda s: None)

    def test_stderr_tail_recorded_scrubbed_and_printed(self):
        err = "ERROR: x " * 60 + "Sign in to confirm you're not a bot token=SECRET123abc Authorization: Bearer abcdef.ghi apify_api_ZZZ999"
        with mock.patch.object(P.subprocess, "run", return_value=proc("", 1, err)), mock.patch.object(P.sys, "stderr") as se:
            items, st = P.tiktok_tag("x", 3)
        self.assertFalse(st["ok"]); self.assertIn("not a bot", st["reason"])
        for secret in ("SECRET123abc", "abcdef.ghi", "ZZZ999"): self.assertNotIn(secret, st["reason"])
        self.assertLessEqual(len(P.tail(err)), 200)
        self.assertTrue(any("not a bot" in str(c) for c in se.write.call_args_list))
        log = N.StatusLog()
        for k in range(8): log.add(P._status("tiktok", False, f"r{k % 7}"))
        log.add(P._status("tiktok", False, "r1")); self.assertEqual(len(log.as_dict()["tiktok"]["reasons"]), 5); self.assertEqual(len(set(log.as_dict()["tiktok"]["reasons"])), 5)

    def test_http_failure_records_scrubbed_body_tail(self):
        import io
        e = urllib.error.HTTPError("u", 401, "x", {}, io.BytesIO(b'{"error":"bad token=abc123456 login required"}'))
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=e):
            data, err = P._http_json(urllib.request.Request("http://x"))
        self.assertIsNone(data); self.assertIn("HTTP 401", err); self.assertIn("login required", err); self.assertNotIn("abc123456", err)

    def test_flat_entry_fallback_marks_metadata_partial(self):
        flat = {"entries": [{"id": "a1", "url": "https://www.youtube.com/shorts/a1", "title": "Abs #fitness", "channel": "Chan", "view_count": 5000, "duration": 20},
                            {"title": "no id"}]}
        def run(cmd, **kw): return proc(json.dumps(flat)) if "--flat-playlist" in cmd else proc("", 1, "ERROR: Sign in to confirm you're not a bot")
        with mock.patch.object(P.subprocess, "run", side_effect=run) as r:
            items, st = P.youtube_shorts("fitness", 2)
        self.assertTrue(st["ok"]); self.assertEqual(len(items), 1); it = items[0]
        self.assertTrue(it["metadata_partial"]); self.assertEqual((it["id"], it["views"], it["uploader"], it["followers"], it["upload_ts"]), ("a1", 5000, "Chan", None, None))
        self.assertIn("metadata_partial", st["reason"]); self.assertIn("not a bot", st["reason"]); self.assertIn("1 of 2 items skipped", st["reason"])
        self.assertEqual(r.call_count, 2)    # one listing + one metadata call; no retry with another client
        rep = N.build_report("x", ["fitness"], N.StatusLog(), 2, plat=types.SimpleNamespace(youtube_shorts=lambda t, n: (items, st), tiktok_tag=lambda t, n: ([], P._status("tiktok", False, "b")),
                                                                                    instagram_tag=lambda t, n: ([], P._status("instagram", False, "b"))), now=NOW)
        self.assertEqual(rep["sample_count"], 1); self.assertEqual(rep["score"], 0.0); self.assertIn("tiktok: no samples", rep["coverage_note"]); self.assertIn("metadata_partial", rep["coverage_note"])


class AllFailPlat:
    """Every platform fails; play store works."""
    PLAYSTORE_CATEGORIES = P.PLAYSTORE_CATEGORIES
    _status = staticmethod(P._status)
    def __init__(self, playstore=True): self.calls, self.playstore = [], playstore
    def playstore_scan_status(self):
        if not self.playstore: return {}, P._status("playstore", False, "down")
        inst = {c: {"keyword": kw, "apps": 30, "installs": 1000 * (k + 1)} for k, (c, kw) in enumerate(P.PLAYSTORE_CATEGORIES.items())}
        return inst, P._status("playstore", True, None, len(inst))
    def youtube_shorts(self, q, n=10): self.calls.append(("yt", q)); return [], P._status("youtube", False, "listing returned no entries")
    def tiktok_tag(self, t, n=10): self.calls.append(("tt", t)); return [], P._status("tiktok", False, "blocked")
    def instagram_tag(self, t, n=10): self.calls.append(("ig", t)); return [], P._status("instagram", False, "login wall")


class SeedAndFallbackTest(unittest.TestCase):
    def test_tiktok_and_instagram_queried_from_seeds_when_youtube_fails(self):
        fp = AllFailPlat()
        N.niches(5, per_tag=1, per_seed=2, out_dir=tempfile.mkdtemp(), niches_path="/nonexistent", classify=None, plat=fp, now=NOW, write=False)
        tt = {t for k, t in fp.calls if k == "tt"}; ig = {t for k, t in fp.calls if k == "ig"}
        for tag in ("fitness", "workout", "mealprep", "personalfinance", "learnenglish", "studytips", "dogs", "momlife", "skincare"):
            self.assertIn(tag, tt); self.assertIn(tag, ig)

    def test_classifier_failure_gives_five_play_store_fallback_niches(self):
        def classify(s, p): raise RuntimeError("boom")
        doc = N.niches(5, per_tag=1, per_seed=2, out_dir=tempfile.mkdtemp(), niches_path="/nonexistent", classify=classify, plat=AllFailPlat(), now=NOW, write=False)
        self.assertEqual(len(doc["niches"]), 5); self.assertIn("classifier failed", doc["classify"]["reason"]); self.assertIn("fallback", doc["classify"])
        top5 = sorted(P.PLAYSTORE_CATEGORIES, key=lambda c: -list(P.PLAYSTORE_CATEGORIES).index(c))[:5]   # installs grow with list position
        self.assertEqual({r["category"] for r in doc["niches"]}, set(top5))
        for r in doc["niches"]: self.assertEqual(r["hashtags"], N.SEED_TAGS[r["category"]]); self.assertTrue(r["fallback"])

    def test_empty_classifier_result_also_falls_back(self):
        doc = N.niches(5, per_tag=1, per_seed=2, out_dir=tempfile.mkdtemp(), niches_path="/nonexistent", classify=lambda s, p: {"niches": []}, plat=AllFailPlat(), now=NOW, write=False)
        self.assertEqual(len(doc["niches"]), 5)

    def test_all_platforms_failing_still_five_niches_score_zero_coverage_noted(self):
        for ps in (True, False):
            d = tempfile.mkdtemp()
            doc = N.niches(5, per_tag=1, per_seed=2, out_dir=d, niches_path="/nonexistent", classify=None, plat=AllFailPlat(ps), now=NOW)
            self.assertEqual(len(doc["niches"]), 5)
            for r in doc["niches"]:
                self.assertEqual(r["score"], 0.0); self.assertEqual(r["sample_count"], 0); self.assertTrue(r["hashtags"])
                self.assertEqual(r["platform_coverage"], {"youtube": 0, "tiktok": 0, "instagram": 0})
                for pl in ("youtube", "tiktok", "instagram"): self.assertIn(pl + ": no samples", r["coverage_note"])
            self.assertEqual(len(json.load(open(os.path.join(d, "niches.json")))["niches"]), 5)
            self.assertEqual(len(os.listdir(os.path.join(d, "niches"))), 5)


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, P, "limiter", P.limiter)
        P.limiter = P.RateLimiter(0, sleep=lambda s: None)

    def test_probe_writes_probe_json_and_table(self):
        def run(cmd, **kw):
            if "--flat-playlist" in cmd: return proc(fx("yt_flat.json"))
            if "-J" in cmd: return proc("", 1, "ERROR: Sign in to confirm you're not a bot token=SECRET9999")
            out = cmd[cmd.index("-o") + 1]; open(out.replace("%(id)s", "vid").replace("%(ext)s", "mp4"), "wb").write(b"x" * 10)
            return proc("")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(P.subprocess, "run", side_effect=run), \
             mock.patch.object(P, "instagram_tag", return_value=([], {**P._status("instagram", False, "APIFY_TOKEN not set; HTTP 401"), "related_tags": []})):
            doc = P.probe(d); on_disk = json.load(open(os.path.join(d, "probe.json")))
        self.assertEqual(doc["platforms"].keys(), on_disk["platforms"].keys()); self.assertEqual(set(on_disk["platforms"]), {"youtube", "tiktok", "instagram"})
        yt = on_disk["platforms"]["youtube"]
        self.assertTrue(yt["list"]["ok"]); self.assertEqual(yt["list"]["count"], 2); self.assertFalse(yt["metadata"]["ok"])
        self.assertIn("not a bot", yt["metadata"]["stderr_tail"]); self.assertNotIn("SECRET9999", json.dumps(on_disk))
        self.assertTrue(yt["download"]["ok"]); self.assertEqual(yt["download"]["bytes"], 10)
        self.assertFalse(on_disk["platforms"]["instagram"]["list"]["ok"]); self.assertIn("HTTP 401", on_disk["platforms"]["instagram"]["list"]["reason"])
        self.assertIn("youtube", P.probe_table(doc)); self.assertIn("instagram", P.probe_table(doc))

    def test_probe_stage_registered(self):
        from engine import pipeline
        self.assertIn("autoloop_probe", pipeline.STAGES)
        import yaml
        text = open(os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "stage.yml")).read(); yaml.safe_load(text)
        self.assertIn('"$STAGE" = "autoloop_probe"', text)


class BudgetTest(unittest.TestCase):
    def test_caps_shared_by_two_ledgers_on_one_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x", "ledger.json")
            a, b = B.Ledger(path), B.Ledger(path)
            for _ in range(40): self.assertTrue(a.note_fetch("youtube"))
            self.assertFalse(b.can_fetch("youtube")); self.assertFalse(b.note_fetch("youtube")); self.assertTrue(b.can_fetch("tiktok"))
            for _ in range(40): self.assertTrue(b.note_fetch("tiktok"))
            for _ in range(40): self.assertTrue(a.note_fetch("instagram"))
            self.assertFalse(a.note_fetch("instagram")); st = b.status()
            self.assertEqual(st["fetches"]["total"], 120); self.assertEqual(st["fetches"]["by_platform"], {"youtube": 40, "tiktok": 40, "instagram": 40})
            self.assertFalse(b.can_fetch("other"))        # 120 total reached
            for _ in range(25): self.assertTrue((a if _ % 2 else b).note_reel())
            self.assertFalse(a.note_reel()); self.assertFalse(b.can_reel()); self.assertEqual(a.status()["reels"], {"made": 25, "left": 0})

    def test_total_total_cap_without_per_platform(self):
        with tempfile.TemporaryDirectory() as d:
            l = B.Ledger(os.path.join(d, "l.json"), {"fetches": 3, "fetches_per_platform": 2})
            self.assertTrue(l.note_fetch("a") and l.note_fetch("a")); self.assertFalse(l.note_fetch("a")); self.assertTrue(l.note_fetch("b")); self.assertFalse(l.note_fetch("c"))

    def test_spend_check_raises_before_crossing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "l.json"); a, b = B.Ledger(p), B.Ledger(p)
            a.note_spend(1.50); b.note_calls([{"est_usd": 0.45}, {"est_usd": 0.01}])
            self.assertAlmostEqual(a.status()["spend_usd"], 1.96)
            self.assertTrue(b.can_spend(0.04)); self.assertFalse(b.can_spend(0.05))
            a.check(next_est=0.04)
            with self.assertRaises(B.BudgetExceeded): b.check(next_est=0.05)
            with self.assertRaises(B.BudgetExceeded): b.check(cost_so_far=1.99, next_est=0.02)   # a caller's own running total
            self.assertAlmostEqual(a.status()["spend_left_usd"], 0.04)

    def test_metered_counts_usage_buffer(self):
        from engine import usage
        usage.reset()
        with tempfile.TemporaryDirectory() as d:
            l = B.Ledger(os.path.join(d, "l.json"))
            r = l.metered(lambda: usage.record("claude", "claude-haiku-5-5", 100_000, 0, purpose="t") and "done")
            self.assertEqual(r, "done"); self.assertAlmostEqual(l.status()["spend_usd"], 0.01)
            l.note_spend(1.985)
            with self.assertRaises(B.BudgetExceeded): l.metered(lambda: "never")
        usage.reset()


if __name__ == "__main__":
    unittest.main()
