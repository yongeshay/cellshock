"""Apify (paid third-party, official API, hard spend caps): request shape, token scrubbing, TikTok/Instagram normalisation, caps, fallbacks, media, result limits. No network."""
import io, json, os, subprocess, tempfile, unittest, urllib.error, urllib.parse
from unittest import mock

from engine.autoloop import ingest as I, platforms as P, budget as B, niches as N, loop as L

FX = os.path.join(os.path.dirname(__file__), "fixtures", "autoloop")
def fxj(name):
    with open(os.path.join(FX, name)) as fh: return json.load(fh)
def proc(stdout="", rc=0, stderr=""): return subprocess.CompletedProcess([], rc, stdout, stderr)


class Resp:
    def __init__(self, data, headers=None):
        self.b = io.BytesIO(data if isinstance(data, bytes) else json.dumps(data).encode()); self.headers = headers or {}
    def read(self, n=-1): return self.b.read(n)
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Env(unittest.TestCase):
    token = "apify_api_SECRET123456"
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ("APIFY_TOKEN", "APIFY_MAX_USD", "APIFY_TIKTOK_VIDEOS")}
        env["APIFY_TOKEN"] = self.token
        p = mock.patch.dict(os.environ, env, clear=True); p.start(); self.addCleanup(p.stop)
        self.addCleanup(setattr, P, "limiter", P.limiter); P.limiter = P.RateLimiter(0, sleep=lambda s: None)
        s = P.apify_session(None); s.__enter__(); self.addCleanup(s.__exit__, None, None, None)


class RequestTest(Env):
    def test_request_has_token_maxitems_charge_cap_timeout(self):
        req = P.apify_request(P.TIKTOK_ACTOR, {"a": 1}, 5, 0.015, "tok")
        u = urllib.parse.urlsplit(req.full_url); q = urllib.parse.parse_qs(u.query)
        self.assertEqual(u.path, "/v2/acts/clockworks~tiktok-scraper/run-sync-get-dataset-items")
        self.assertEqual((q["token"], q["maxItems"], q["maxTotalChargeUsd"], q["timeout"]), (["tok"], ["5"], ["0.0150"], ["120"]))
        self.assertEqual(req.get_method(), "POST"); self.assertEqual(json.loads(req.data), {"a": 1})

    def test_tiktok_listing_call_and_price_estimate(self):
        seen = {}
        def uo(req, timeout=None): seen["url"], seen["body"] = req.full_url, json.loads(req.data); return Resp(fxj("tiktok_apify.json"))
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            items, st = P.tiktok_tag("#Fitness", 5)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(seen["url"]).query)
        self.assertEqual((q["token"], q["maxItems"], q["maxTotalChargeUsd"]), ([self.token], ["5"], ["1.0000"]))   # charge limit = remaining APIFY_MAX_USD (default $1), not the 5 x $0.003 estimate
        self.assertEqual(seen["body"], {"hashtags": ["fitness"], "resultsPerPage": 5, "shouldDownloadVideos": False, "shouldDownloadCovers": False, "shouldDownloadSubtitles": False})
        self.assertEqual(len(items), 2); self.assertTrue(st["ok"])
        s = P.apify_stats(); self.assertEqual((s["results"], s["calls"]), (2, 1)); self.assertAlmostEqual(s["usd"], 0.006)

    def test_real_charge_header_preferred(self):
        with mock.patch.object(P.urllib.request, "urlopen", return_value=Resp(fxj("tiktok_apify.json"), {"X-Apify-Total-Charge-Usd": "0.0021"})):
            P.tiktok_tag("fitness", 5)
        self.assertAlmostEqual(P.apify_stats()["usd"], 0.0021)

    def test_token_scrubbed_from_errors_and_stderr(self):
        def uo(req, timeout=None): raise urllib.error.HTTPError(req.full_url, 401, "x", {}, io.BytesIO(f"bad token={self.token} {self.token}".encode()))
        err = io.StringIO()
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo), mock.patch("sys.stderr", err), \
                mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "yt-dlp failed"))):
            items, st = P.tiktok_tag("fitness", 5)
        self.assertFalse(st["ok"]); self.assertIn("HTTP 401", st["reason"])
        self.assertNotIn(self.token, st["reason"]); self.assertNotIn(self.token, err.getvalue()); self.assertNotIn("SECRET123456", err.getvalue())
        self.assertEqual(P.apify_stats()["usd"], 0.0)   # a 4xx is not charged

    def test_timeout_is_charged_at_full_estimate(self):
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=TimeoutError("slow")):
            rows, err, capped = P.apify_run(P.APIFY_ACTOR, {}, 5)
        self.assertIsNone(rows); self.assertAlmostEqual(P.apify_stats()["usd"], 5 * 0.0026)


class NormaliseTest(Env):
    def test_tiktok(self):
        rows = fxj("tiktok_apify.json"); a, b = P.normalise_tiktok_apify(rows[0]), P.normalise_tiktok_apify(rows[1])
        self.assertEqual((a["id"], a["url"], a["title"], a["uploader"], a["followers"]), ("7441234567890123456", "https://www.tiktok.com/@liftqueen/video/7441234567890123456",
                         "leg day finisher #fitness #legday", "liftqueen", 152000))
        self.assertEqual((a["views"], a["likes"], a["comments_count"], a["upload_ts"], a["duration"], a["width"], a["height"]), (610000, 48000, 420, 1765100000, 23, 576, 1024))
        self.assertEqual(a["tags"], ["fitness", "legday"]); self.assertEqual(a["music"], {"id": "7441000000000000001", "title": "original sound", "artist": "liftqueen"})
        self.assertEqual(a["source"], "apify")
        self.assertIsNone(b["followers"]); self.assertIsNone(b["music"]); self.assertEqual(b["tags"], [])

    def test_instagram(self):
        row = fxj("instagram_apify_reels.json")[0]; it = P.normalise_apify(row)
        self.assertEqual((it["uploader"], it["views"], it["likes"], it["duration"], it["tags"]), ("gymrat", 81000, 2300, 31.2, ["fitness", "glutes"]))
        self.assertIsNone(it["followers"]); self.assertEqual(it["music"], {"id": "5501", "title": "Beat", "artist": "DJ X"})
        self.assertEqual(len(P._ig_row_comments(row["latestComments"])), 10)   # at most 10 comments

    def test_instagram_request_and_media_rows(self):
        seen = {}
        def uo(req, timeout=None): seen["url"], seen["body"] = req.full_url, json.loads(req.data); return Resp(fxj("instagram_apify_reels.json"))
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            rows, st = P.instagram_media("Fitness", 8)
        self.assertEqual(seen["body"], {"hashtags": ["fitness"], "resultsType": "reels", "resultsLimit": 12})   # 2x8 = 16, within the Instagram cap of 12
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(seen["url"]).query); self.assertEqual((q["maxItems"], q["maxTotalChargeUsd"]), (["12"], ["1.0000"]))
        self.assertTrue(rows[0]["video_url"].startswith("https://scontent.cdninstagram.com/")); self.assertEqual(len(rows[0]["comments"]), 10)


class CapTest(Env):
    def test_cap_stops_calls_before_exceeding(self):
        os.environ["APIFY_MAX_USD"] = "0.05"
        n = {"c": 0}
        def uo(req, timeout=None): n["c"] += 1; return Resp([dict(fxj("tiktok_apify.json")[0], id=str(n["c"] * 10 + k)) for k in range(5)])
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo), mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "boom"))):
            r = [P.tiktok_tag("fitness", 5) for _ in range(5)]      # each call: est 5 x 0.003 = 0.015 -> 3 calls = 0.045, the 4th would reach 0.06 > 0.05
        self.assertEqual(n["c"], 3); self.assertTrue(all(st["ok"] for _, st in r[:3]))
        self.assertFalse(r[3][1]["ok"]); self.assertTrue(r[3][1].get("cap")); self.assertIn("cap reached", r[3][1]["reason"])
        self.assertLessEqual(P.apify_stats()["usd"], 0.05); self.assertTrue(P.apify_stats()["cap_hit"])

    def test_ledger_cap_default_env_and_reset(self):
        with tempfile.TemporaryDirectory() as d:
            led = B.Ledger(os.path.join(d, "ledger.json")); self.assertEqual(led.caps["apify_usd"], 1.0)
            self.assertTrue(led.can_apify(1.0)); led.note_apify(0.9, 30); self.assertFalse(led.can_apify(0.2)); self.assertTrue(led.can_apify(0.1))
            self.assertEqual(led.status()["apify"], {"usd": 0.9, "left_usd": 0.1, "cap_usd": 1.0, "results": 30, "calls": 1})
            os.environ["APIFY_MAX_USD"] = "0.5"; self.assertEqual(B.Ledger(os.path.join(d, "ledger.json")).caps["apify_usd"], 0.5)
            led.reset_apify(); self.assertEqual(led.status()["apify"]["usd"], 0)

    def test_session_uses_ledger_and_instagram_reports_cap(self):
        with tempfile.TemporaryDirectory() as d:
            led = B.Ledger(os.path.join(d, "ledger.json"), caps={"apify_usd": 0.01}); calls = []
            with P.apify_session(led), mock.patch.object(P.urllib.request, "urlopen", side_effect=lambda *a, **k: calls.append(1)), \
                    mock.patch.object(P, "_ig_public", return_value=(None, "public endpoint: HTTP 401", [])):
                items, st = P.instagram_tag("fitness", 5)    # est 0.013 > 0.01
            self.assertEqual((calls, items, st["ok"], st.get("cap")), ([], [], False, True)); self.assertEqual(led.status()["apify"]["calls"], 0)


class FallbackTest(Env):
    def test_without_token_old_paths(self):
        del os.environ["APIFY_TOKEN"]
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=AssertionError("no apify")), \
                mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "No working app info is available"))) as yl:
            items, st = P.tiktok_tag("fitness", 5)
        self.assertEqual(yl.call_args[0][1], "https://www.tiktok.com/tag/fitness"); self.assertIn("No working app info", st["reason"]); self.assertEqual(P.apify_stats()["calls"], 0)
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 401, "login", {}, None)):
            items, st = P.instagram_tag("fitness", 5)
        self.assertIn("APIFY_TOKEN not set", st["reason"]); self.assertEqual(P.apify_stats()["calls"], 0)

    def test_apify_failure_falls_back_to_ytdlp_recording_both(self):
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 402, "pay", {}, None)), \
                mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "No working app info is available"))):
            items, st = P.tiktok_tag("fitness", 5)
        self.assertIn("HTTP 402", st["reason"]); self.assertIn("No working app info", st["reason"])


class IngestBase(Env):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.out = self.tmp.name
        self.addCleanup(setattr, P, "wait", P.wait); P.wait = lambda platform: None
        self.ledger = B.Ledger(os.path.join(self.out, "ledger.json")); self.ing = I.Ingest(self.out, self.ledger)

    def tt_entry(self):
        item = P.normalise_tiktok_apify(fxj("tiktok_apify.json")[0]); url = I.canonical_url(item["url"])
        return {"hash": I.url_hash(url), "url": url, "platform": "tiktok", "niche": "fit", "source": "listing", "tag": "fitness", "extra": {"item": item, "comments": []}}


class MediaTest(IngestBase):
    def test_tiktok_media_via_ytdlp_single_url(self):
        e = self.tt_entry(); cmds = []
        def run(cmd, **kw):
            cmds.append(cmd); base = cmd[cmd.index("-o") + 1].replace("%(ext)s", ""); open(base + "mp4", "wb").write(b"x"); return proc("")
        with mock.patch("subprocess.run", side_effect=run), mock.patch.object(P.urllib.request, "urlopen", side_effect=AssertionError("no apify video")):
            cov = I.Ingest.run(self.ing, [e], ("tiktok",))
        self.assertEqual(len(cmds), 1); self.assertEqual(cmds[0][-1], "https://www.tiktok.com/@liftqueen/video/7441234567890123456"); self.assertNotIn("-J", cmds[0])
        rec = json.load(open(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertEqual((rec["uploader"], rec["followers"], rec["views"]), ("liftqueen", 152000, 610000)); self.assertTrue(rec["media"]); self.assertEqual(cov["tiktok"]["ok"], 1)

    def test_tiktok_media_failure_recorded_as_unavailable(self):
        e = self.tt_entry()
        with mock.patch("subprocess.run", return_value=proc("", 1, "ERROR: [TikTok] 7441: Unable to extract webpage video data")), \
                mock.patch.object(P.urllib.request, "urlopen", side_effect=AssertionError("videos are off by default")):
            cov = self.ing.run([e], ("tiktok",))
        rec = json.load(open(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertIsNone(rec["media"]); self.assertIn("Unable to extract", rec["fetch_error"]); self.assertEqual(rec["views"], 610000)   # metadata kept
        self.assertEqual((cov["tiktok"]["ok"], cov["tiktok"]["failed"]), (0, 1)); self.assertFalse(self.ing.is_done(e["hash"]))

    def test_tiktok_apify_video_only_when_env_set_and_cap_allows(self):
        e = self.tt_entry(); bodies = []
        def uo(req, timeout=None):
            if "run-sync-get-dataset-items" in req.full_url: bodies.append(json.loads(req.data)); return Resp([{"id": "1", "webVideoUrl": e["url"], "mediaUrls": ["https://api.apify.com/v2/key-value-stores/s/records/v.mp4"]}])
            return Resp(b"MP4")
        os.environ["APIFY_TIKTOK_VIDEOS"] = "1"
        with mock.patch("subprocess.run", return_value=proc("", 1, "ERROR: blocked")), mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            cov = self.ing.run([e], ("tiktok",))
        self.assertTrue(bodies[0]["shouldDownloadVideos"]); self.assertEqual(bodies[0]["postURLs"], [e["url"]]); self.assertEqual(cov["tiktok"]["ok"], 1)

    def test_instagram_media_via_urllib(self):
        row = fxj("instagram_apify_reels.json")[0]; item = P.normalise_apify(row); url = I.canonical_url(item["url"])
        e = {"hash": I.url_hash(url), "url": url, "platform": "instagram", "niche": "fit", "source": "listing", "tag": "fitness",
             "extra": {"item": item, "video_url": row["videoUrl"], "comments": P._ig_row_comments(row["latestComments"])}}
        seen = []
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=lambda req, timeout=None: (seen.append(req.full_url), Resp(b"MP4"))[1]), \
                mock.patch("subprocess.run", side_effect=AssertionError("no yt-dlp for instagram")):
            cov = self.ing.run([e], ("instagram",))
        self.assertEqual(seen, [row["videoUrl"]]); self.assertEqual(cov["instagram"]["ok"], 1)


class LimitsTest(IngestBase):
    def test_ingest_queue_uses_at_most_8_results_per_niche_per_platform(self):
        rows = [dict(fxj("tiktok_apify.json")[0], id=str(i), webVideoUrl=f"https://www.tiktok.com/@u{i}/video/{i}") for i in range(10)]
        calls = []
        def uo(req, timeout=None):
            b = json.loads(req.data); n = int(urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["maxItems"][0]); calls.append(n)
            return Resp(rows[:n] if "clockworks" in req.full_url else [])
        rep = {"slug": "fit", "hashtags": ["a", "b", "c"], "samples": []}
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            q = self.ing.build_queue([rep], 20, ("tiktok",))
        self.assertLessEqual(sum(calls), 8); self.assertEqual(len(q), min(8, len(q))); self.assertEqual(sum(calls), 8)
        self.assertEqual(self.ing.cov["tiktok"]["apify"]["results"], 8); self.assertAlmostEqual(self.ing.cov["tiktok"]["apify"]["usd"], 0.024)
        self.assertEqual(self.ledger.status()["apify"]["results"], 8)

    def test_ingest_cap_status(self):
        led = B.Ledger(os.path.join(self.out, "l2.json"), caps={"apify_usd": 0.0}); ing = I.Ingest(self.out, led)
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=AssertionError("capped")), mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "x"))):
            q = ing.build_queue([{"slug": "fit", "hashtags": ["a", "b"], "samples": []}], 5, ("tiktok",)); cov = ing.run(q, ("tiktok",))
        self.assertEqual(cov["tiktok"]["status"], "cap"); self.assertTrue(cov["tiktok"]["apify"]["cap_hit"])

    def test_niche_derivation_uses_at_most_80_apify_results(self):
        counts = {"n": 0}
        def uo(req, timeout=None):
            n = int(urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["maxItems"][0]); counts["n"] += n
            if "clockworks" in req.full_url: return Resp([dict(fxj("tiktok_apify.json")[0], id=str(counts["n"] + k)) for k in range(n)])
            return Resp([dict(fxj("instagram_apify_reels.json")[0], id=str(counts["n"] + k)) for k in range(n)])
        status = N.StatusLog()
        with P.apify_session(self.ledger), mock.patch.object(P.urllib.request, "urlopen", side_effect=uo), \
                mock.patch.object(P, "youtube_shorts", return_value=([], P._status("youtube", False, "x"))):
            N.collect(status, dict(P.PLAYSTORE_CATEGORIES), 6, 6)
            stats = P.apify_stats()
        self.assertEqual(len(P.PLAYSTORE_CATEGORIES), 8); self.assertEqual(stats["results"], 80); self.assertLessEqual(counts["n"], 80)
        self.assertAlmostEqual(stats["usd"], 40 * 0.003 + 40 * 0.0026)   # $0.224
        self.assertEqual(stats["by_actor"][P.TIKTOK_ACTOR]["results"], 40); self.assertEqual(stats["by_actor"][P.APIFY_ACTOR]["results"], 40)

    def test_niches_json_records_apify_and_status_cap(self):
        with tempfile.TemporaryDirectory() as d:
            led = B.Ledger(os.path.join(d, "ledger.json"), caps={"apify_usd": 0.0})
            with mock.patch.object(P, "playstore_scan_status", return_value=({}, P._status("playstore", False, "x"))), \
                    mock.patch.object(P, "youtube_shorts", return_value=([], P._status("youtube", False, "x"))), \
                    mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "x"))), \
                    mock.patch.object(P, "_ig_public", return_value=(None, "login wall", [])), mock.patch.object(P.urllib.request, "urlopen", side_effect=AssertionError("capped")):
                doc = N.niches(n=2, out_dir=d, classify=None, ledger=led)
            self.assertIn("apify", doc); self.assertTrue(doc["apify"]["cap_hit"]); self.assertEqual(doc["platform_status"]["tiktok"]["status"], "cap")
            self.assertEqual(json.load(open(os.path.join(d, "niches.json")))["apify"]["calls"], 0)


class LoopTest(unittest.TestCase):
    def test_loop_resets_and_logs_apify_spend(self):
        import types
        with tempfile.TemporaryDirectory() as d:
            led = B.Ledger(os.path.join(d, "data", "autoloop", "ledger.json")); led.note_apify(0.5, 100)
            def ph(a, root): led.note_apify(0.1, 30); return {"n": 1}
            a = types.SimpleNamespace(niches_count=3, per_platform=5, top=25, reels=0, autonomous=False, dispatch=False, save=False)
            lp = L.Loop(a, root=d, ledger=led, phases={"niches": ph, "ingest": ph, "teardown": lambda a, r: {}, "briefs": lambda a, r: []})
            lp.run(); log = [json.loads(x) for x in open(lp.log_path)]
            nich = [r for r in log if r["phase"] == "niches"][0]; self.assertIn('"apify_usd": 0.1', nich["detail"]); self.assertIn('"apify_results": 30', nich["detail"])
            self.assertIn('"apify"', [r for r in log if r["phase"] == "done"][0]["detail"])


def http400(msg, typ="max-total-charge-usd-below-minimum"):
    body = json.dumps({"error": {"type": typ, "message": msg}})
    return urllib.error.HTTPError("https://api.apify.com/x", 400, "Bad Request", {}, io.BytesIO(body.encode()))


def charge_of(req): return urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["maxTotalChargeUsd"][0]


class ChargeFloorTest(Env):
    def test_charge_is_remaining_cap_with_floor(self):
        sent = []
        def uo(req, timeout=None): sent.append(charge_of(req)); return Resp([])
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            os.environ["APIFY_MAX_USD"] = "1.00"; P.apify_run(P.TIKTOK_ACTOR, {}, 5)
            os.environ["APIFY_MAX_USD"] = "0.30"; P.apify_run(P.TIKTOK_ACTOR, {}, 5)   # remaining below the floor -> the floor
        self.assertEqual(sent, ["1.0000", "0.5000"])

    def test_charge_uses_remaining_after_spend(self):
        os.environ["APIFY_MAX_USD"] = "1.00"; sent = []
        def uo(req, timeout=None): sent.append(charge_of(req)); return Resp(fxj("tiktok_apify.json"))
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            P.apify_run(P.TIKTOK_ACTOR, {}, 5); P.apify_run(P.TIKTOK_ACTOR, {}, 5)
        self.assertEqual(sent, ["1.0000", "0.9940"])   # 2 results x $0.003 spent by the first call

    def test_retry_once_with_parsed_minimum(self):
        sent = []
        def uo(req, timeout=None):
            sent.append(charge_of(req))
            if len(sent) == 1: raise http400("Maximum cost per run must be at least $0.75, but was $0.5000")
            return Resp(fxj("tiktok_apify.json"))
        os.environ["APIFY_MAX_USD"] = "1.00"
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            rows, err, capped = P.apify_run(P.TIKTOK_ACTOR, {}, 5)
        self.assertEqual(len(sent), 2); self.assertEqual(sent[1], "0.7500"); self.assertTrue(rows); self.assertIsNone(err)

    def test_minimum_above_cap_marks_cap_with_full_message(self):
        os.environ["APIFY_MAX_USD"] = "0.60"; calls = []
        def uo(req, timeout=None): calls.append(1); raise http400(f"Maximum cost must be at least $5.00 token={self.token}")
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo), \
                mock.patch.object(P, "_ytdlp_listing", return_value=([], P._status("tiktok", False, "yt-dlp failed"))):
            items, st = P.tiktok_tag("fitness", 5)
        self.assertEqual(len(calls), 1); self.assertTrue(st.get("cap")); self.assertFalse(st["ok"])
        self.assertIn("max-total-charge-usd-below-minimum: Maximum cost must be at least $5.00", st["reason"]); self.assertNotIn(self.token, st["reason"])

    def test_minimum_without_amount_is_cap_no_retry(self):
        calls = []
        def uo(req, timeout=None): calls.append(1); raise http400("Maximum cost is too low")
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            rows, err, capped = P.apify_run(P.TIKTOK_ACTOR, {}, 5)
        self.assertEqual(len(calls), 1); self.assertTrue(capped); self.assertIn("Maximum cost is too low", err)

    def test_error_message_up_to_300_chars(self):
        def uo(req, timeout=None): raise http400("x" * 500, typ="other-error")
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            rows, err, capped = P.apify_run(P.TIKTOK_ACTOR, {}, 5)
        self.assertFalse(capped); self.assertEqual(len(err.split(": HTTP 400: ")[1]) if ": HTTP 400: " in err else len(err.split("HTTP 400: ")[1]), 300)


class InstagramVideoFilterTest(Env):
    def rows(self, n_video, n_image):
        base = fxj("instagram_apify_reels.json")[0]
        v = [dict(base, id=f"v{i}", shortCode=f"V{i}", url=f"https://www.instagram.com/reel/V{i}/", type="Video", videoUrl=f"https://cdn/v{i}.mp4") for i in range(n_video)]
        im = [dict(base, id=f"i{i}", shortCode=f"I{i}", url=f"https://www.instagram.com/p/I{i}/", type="Image", videoUrl=None) for i in range(n_image // 2)] + \
             [dict(base, id=f"s{i}", shortCode=f"S{i}", url=f"https://www.instagram.com/p/S{i}/", type="Sidecar", videoUrl="https://cdn/s.jpg") for i in range(n_image - n_image // 2)]
        return v + im

    def test_non_video_filtered_and_counted(self):
        with mock.patch.object(P.urllib.request, "urlopen", return_value=Resp(self.rows(3, 5))):
            rows, st = P.instagram_media("fitness", 6)
        self.assertEqual(len(rows), 3); self.assertTrue(all(r["video_url"].endswith(".mp4") for r in rows))
        self.assertEqual((st["dropped_non_video"], st["fetched"], st["count"]), (5, 8, 3))

    def test_results_limit_doubles_within_cap(self):
        seen = []
        def uo(req, timeout=None):
            if req.data: seen.append((json.loads(req.data)["resultsLimit"], urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["maxItems"][0]))
            return Resp([])
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=uo):
            for n in (3, 5, 8): P.instagram_media("fitness", n)
        self.assertEqual(seen, [(6, "6"), (10, "10"), (12, "12")])
        self.assertEqual((P.ig_results_limit(1), P.ig_results_limit(20)), (2, 20))   # never below the wanted count

    def test_ingest_counts_dropped_in_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            ing = I.Ingest(d, B.Ledger(os.path.join(d, "ledger.json")))
            with mock.patch.object(P.urllib.request, "urlopen", return_value=Resp(self.rows(4, 6))):
                q = ing.build_queue([{"slug": "fit", "hashtags": ["fit"], "samples": []}], 5, ("instagram",))
        self.assertEqual(len(q), 4); self.assertTrue(all(e["extra"]["video_url"] for e in q))
        self.assertEqual(ing.cov["instagram"]["dropped_non_video"], 6)


if __name__ == "__main__": unittest.main()