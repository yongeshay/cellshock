"""engine/autoloop/ingest: URL canonicalisation, queue building, yt-dlp / Apify / Instagram fetching, caps, blocked platforms, coverage. No network."""
import io, json, os, subprocess, tempfile, unittest
from unittest import mock

from engine.autoloop import ingest as I, platforms as P, budget as B

FX = os.path.join(os.path.dirname(__file__), "fixtures", "autoloop")
def fx(name):
    with open(os.path.join(FX, name)) as fh: return fh.read()
def fxj(name): return json.loads(fx(name))
def proc(stdout="", rc=0, stderr=""): return subprocess.CompletedProcess([], rc, stdout, stderr)

YT = "https://www.youtube.com/shorts/abc123"
TT = "https://www.tiktok.com/@u/video/777"


class FakeResp:
    def __init__(self, data=b"MP4DATA"): self.b = io.BytesIO(data)
    def read(self, n=-1): return self.b.read(n)
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.out = self.tmp.name
        self.calls = []   # ordered log of ("wait", platform) / ("net", kind)
        self.addCleanup(setattr, P, "wait", P.wait)
        P.wait = lambda platform: self.calls.append(("wait", platform))
        self.ledger = B.Ledger(os.path.join(self.out, "ledger.json"))
        self.ing = I.Ingest(self.out, self.ledger)

    def entry(self, url, platform=None, extra=None):
        c = I.canonical_url(url)
        e = {"hash": I.url_hash(c), "url": c, "platform": platform or I.platform_of(c), "niche": "fit", "source": "sample", "tag": None}
        if extra: e["extra"] = extra
        return e

    def fake_ytdlp(self, info_json=None, info_for=None, dl_stderr="", dl_rc=0, meta_stderr="", meta_rc=0, write_media=True):
        info_json = info_json if info_json is not None else fx("ingest_yt_info.json")
        def run(cmd, **kw):
            if "-J" in cmd:
                self.calls.append(("net", "meta"))
                if meta_rc: return proc("", meta_rc, meta_stderr)
                return proc(info_for(cmd) if info_for else info_json)
            self.calls.append(("net", "dl"))
            if dl_rc: return proc("", dl_rc, dl_stderr)
            if write_media:
                base = cmd[cmd.index("-o") + 1].replace("%(ext)s", "")
                open(base + "mp4", "wb").write(b"x")
                open(base + "en.vtt", "w").write("WEBVTT")
                open(base + "de.vtt", "w").write("WEBVTT")
            return proc("")
        return mock.patch("subprocess.run", side_effect=run)


class UrlTest(unittest.TestCase):
    def test_same_video_one_hash(self):
        urls = ["https://www.youtube.com/shorts/abc123", "https://youtube.com/watch?v=abc123&t=5s&feature=share", "https://youtu.be/abc123?si=zz",
                "HTTPS://M.YouTube.com/shorts/abc123#x"]
        self.assertEqual({I.url_hash(u) for u in urls}, {I.url_hash(YT)})
        self.assertEqual(I.canonical_url("https://youtu.be/abc123"), YT)
        self.assertNotEqual(I.url_hash("https://www.youtube.com/watch?v=other"), I.url_hash(YT))

    def test_tiktok_and_instagram(self):
        self.assertEqual(I.canonical_url("https://WWW.TikTok.com/@U/video/777?lang=en#a"), TT)
        want = "https://www.instagram.com/reel/Cx1/"
        for u in ("https://www.instagram.com/p/Cx1/", "https://instagram.com/reel/Cx1/?igsh=1", "https://www.instagram.com/someone/reel/Cx1"):
            self.assertEqual(I.canonical_url(u), want)
        self.assertEqual(I.url_hash(YT), __import__("hashlib").sha1(YT.encode()).hexdigest())


class QueueTest(Base):
    def report(self):
        return {"slug": "fit", "name": "fit", "hashtags": ["fitness", "abs"],
                "samples": [{"url": "https://youtu.be/abc123", "platform": "youtube"}, {"url": TT, "platform": "tiktok"}]}

    def test_queue_from_reports_and_listings(self):
        lst = [{"url": "https://www.youtube.com/watch?v=abc123"}, {"url": "https://www.youtube.com/shorts/new1"}, {"url": "https://www.youtube.com/shorts/new2"}]
        with mock.patch.object(P, "youtube_shorts", return_value=(lst, {"ok": True})) as ys, \
             mock.patch.object(P, "tiktok_tag", return_value=([], {"ok": False, "reason": "tiktok down"})):
            q = self.ing.build_queue([self.report()], per_platform=3, platforms=("youtube", "tiktok"))
        yt = [e["url"] for e in q if e["platform"] == "youtube"]
        self.assertEqual(yt, [YT, "https://www.youtube.com/shorts/new1", "https://www.youtube.com/shorts/new2"])   # sample + listing duplicate -> one
        self.assertEqual(len({e["hash"] for e in q}), len(q))
        self.assertEqual(ys.call_count, 1)
        self.assertEqual(json.load(open(os.path.join(self.out, "queue.json"))), q)
        self.assertEqual(self.ing.cov["youtube"]["queued"], 3); self.assertEqual(self.ing.cov["tiktok"]["queued"], 1)
        self.assertIn("tiktok down", self.ing.list_reasons["tiktok"][0])

    def test_skips_already_fetched(self):
        h = I.url_hash(YT)
        os.makedirs(os.path.join(self.out, "videos")); json.dump({"hash": h, "fetch_error": None}, open(os.path.join(self.out, "videos", h + ".json"), "w"))
        with mock.patch.object(P, "youtube_shorts", return_value=([], {"ok": True})), mock.patch.object(P, "tiktok_tag", return_value=([], {"ok": True})):
            q = self.ing.build_queue([self.report()], per_platform=1, platforms=("youtube", "tiktok"))
        self.assertEqual([e["platform"] for e in q], ["tiktok"])
        self.assertEqual(self.ing.cov["youtube"]["already_fetched"], 1)

    def test_chosen_niches_top3_and_names(self):
        reps = [{"slug": s, "samples": []} for s in "abcd"]
        json.dump({"niches": reps}, open(os.path.join(self.out, "niches.json"), "w"))
        self.assertEqual([r["slug"] for r in self.ing.chosen_niches()], ["a", "b", "c"])
        self.assertEqual([r["slug"] for r in self.ing.chosen_niches(["d", "B"])], ["d", "b"])


class YtdlpTest(Base):
    def run_one(self, url=YT, **kw):
        e = self.entry(url)
        with self.fake_ytdlp(**kw): cov = self.ing.run([e], ("youtube", "tiktok", "instagram")); 
        return e, cov

    def test_success_writes_record(self):
        e, cov = self.run_one()
        rec = json.load(open(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertEqual(len(rec["comments"]), 50)
        self.assertEqual([c["likes"] for c in rec["comments"]], list(range(69, 19, -1)))
        self.assertTrue(rec["media"].endswith(e["hash"] + ".mp4")); self.assertTrue(rec["subs"].endswith(".en.vtt"))
        for k in ("hash", "url", "platform", "id", "niche", "title", "description", "uploader", "uploader_id", "followers", "views", "likes", "comments_count",
                  "upload_ts", "duration", "width", "height", "tags", "music", "media", "subs", "comments", "fetched_at", "fetch_error"): self.assertIn(k, rec)
        self.assertEqual((rec["platform"], rec["followers"], rec["fetch_error"], rec["id"]), ("youtube", 25000, None, "abc123"))
        self.assertEqual(set(rec["comments"][0]), {"text", "likes", "author"})
        self.assertEqual((cov["youtube"]["ok"], cov["youtube"]["status"]), (1, "ok"))
        self.assertEqual(self.ledger.status()["fetches"]["by_platform"], {"youtube": 1})

    def test_too_long_skipped_without_ledger(self):
        e, cov = self.run_one(info_json=fx("ingest_yt_long.json"))
        self.assertEqual(cov["youtube"]["skipped"], 1); self.assertEqual(cov["youtube"]["reasons"], {"too_long": 1})
        self.assertFalse(os.path.exists(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertEqual(self.ledger.status()["fetches"]["total"], 0)
        self.assertNotIn(("net", "dl"), self.calls)

    def test_ledger_cap_stops_platform(self):
        ents = [self.entry(f"https://www.youtube.com/shorts/v{i}") for i in range(4)]
        ledger = B.Ledger(os.path.join(self.out, "ledger.json"), caps={"fetches_per_platform": 2})
        self.ing.ledger = ledger
        with self.fake_ytdlp(): cov = self.ing.run(ents, ("youtube",))
        c = cov["youtube"]
        self.assertTrue(c["cap_hit"]); self.assertEqual((c["ok"], c["skipped"]), (2, 2)); self.assertEqual(c["reasons"]["cap"], 2)
        self.assertEqual(self.calls.count(("net", "dl")), 2)
        self.assertEqual(self.ledger.status()["fetches"]["by_platform"], {"youtube": 2})

    def test_caps_never_exceeded_across_ledgers(self):
        a, b = B.Ledger(os.path.join(self.out, "ledger.json")), B.Ledger(os.path.join(self.out, "ledger.json"))
        got = {"youtube": 0, "tiktok": 0, "instagram": 0}
        for i in range(200):
            for led in (a, b):
                p = ("youtube", "tiktok", "instagram")[i % 3]
                if led.note_fetch(p): got[p] += 1
        self.assertTrue(all(v <= 40 for v in got.values())); self.assertLessEqual(sum(got.values()), 120); self.assertEqual(sum(got.values()), 120)

    def test_blocked_platform_others_continue(self):
        yt = [self.entry(f"https://www.youtube.com/shorts/b{i}") for i in range(5)]
        tt = self.entry(TT)
        def run(cmd, **kw):
            if "youtube.com" in cmd[-1]: return proc("", 1, "ERROR: [youtube] b0: Sign in to confirm you're not a bot")
            return proc(fx("ingest_yt_info.json").replace('"abc123"', '"777"')) if "-J" in cmd else self._dl(cmd)
        with mock.patch("subprocess.run", side_effect=run): cov = self.ing.run(yt + [tt], ("youtube", "tiktok"))
        self.assertEqual(cov["youtube"]["status"], "blocked"); self.assertEqual(cov["youtube"]["reasons"]["bot_check"], 3)
        self.assertEqual(cov["youtube"]["skipped"], 2)    # stopped after 3 blocks, no more calls
        self.assertEqual((cov["tiktok"]["ok"], cov["tiktok"]["status"]), (1, "ok"))
        self.assertEqual(self.ledger.status()["fetches"]["by_platform"], {"tiktok": 1})

    def _dl(self, cmd):
        base = cmd[cmd.index("-o") + 1].replace("%(ext)s", ""); open(base + "mp4", "wb").write(b"x"); return proc("")

    def test_transient_failure_retried_once(self):
        n = {"i": 0}
        def run(cmd, **kw):
            if "-J" in cmd:
                n["i"] += 1
                return proc("", 1, "ERROR: boom extractor") if n["i"] == 1 else proc(fx("ingest_yt_info.json"))
            return self._dl(cmd)
        with mock.patch("subprocess.run", side_effect=run): cov = self.ing.run([self.entry(YT)], ("youtube",))
        self.assertEqual((cov["youtube"]["ok"], cov["youtube"]["failed"], n["i"]), (1, 0, 2))

    def test_download_failure_records_error_and_is_requeued(self):
        e, cov = self.run_one(dl_rc=1, dl_stderr="ERROR: nope extractor")
        rec = json.load(open(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertIsNone(rec["media"]); self.assertIn("nope", rec["fetch_error"]); self.assertEqual(cov["youtube"]["failed"], 1)
        self.assertFalse(self.ing.is_done(e["hash"]))

    def test_rate_limiter_before_every_network_call(self):
        self.run_one()
        self.assertEqual(self.calls, [("wait", "youtube"), ("net", "meta"), ("wait", "youtube"), ("net", "dl")])


class InstagramTest(Base):
    def apify_entry(self):
        row = fxj("ingest_apify_items.json")[0]
        item = P.normalise_apify(row)
        return self.entry("https://www.instagram.com/p/Cx1/", extra={"item": item, "video_url": row["videoUrl"], "comments": P._ig_row_comments(row["latestComments"])})

    def test_apify_path(self):
        e = self.apify_entry(); seen = []
        def uo(req, timeout=None): seen.append((req.full_url, req.get_header("User-agent"))); self.calls.append(("net", "ig")); return FakeResp()
        with mock.patch("urllib.request.urlopen", side_effect=uo), mock.patch.dict(os.environ, {"APIFY_TOKEN": "t"}):
            cov = self.ing.run([e], ("instagram",))
        rec = json.load(open(os.path.join(self.out, "videos", e["hash"] + ".json")))
        self.assertEqual(seen[0][0], "https://cdn.example/a1.mp4"); self.assertIn("Mozilla", seen[0][1])
        self.assertEqual([c["text"] for c in rec["comments"]], ["hi", "lo"]); self.assertEqual(rec["uploader"], "lifter"); self.assertTrue(os.path.exists(os.path.join(self.out, "media", e["hash"] + ".mp4")))
        self.assertEqual(cov["instagram"]["status"], "ok"); self.assertEqual(self.calls, [("wait", "instagram"), ("net", "ig")])

    def test_unsupported_without_video_source(self):
        e = self.entry("https://www.instagram.com/reel/Cx1/")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network")), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APIFY_TOKEN", None); cov = self.ing.run([e], ("instagram",))
        c = cov["instagram"]; self.assertEqual((c["status"], c["skipped"], c["attempted"]), ("unsupported", 1, 0)); self.assertEqual(self.ledger.status()["fetches"]["total"], 0)

    def test_public_listing_carries_video_url(self):
        rep = {"slug": "fit", "hashtags": ["fit"], "samples": []}
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(fx("ingest_ig_web_info.json").encode())), mock.patch.dict(os.environ, {}):
            os.environ.pop("APIFY_TOKEN", None)
            q = self.ing.build_queue([rep], 2, ("instagram",))
        self.assertEqual(q[0]["url"], "https://www.instagram.com/reel/Cz9/"); self.assertEqual(q[0]["extra"]["video_url"], "https://cdn.example/v7.mp4")
        with mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            cov = self.ing.run(q, ("instagram",))
        self.assertEqual(cov["instagram"]["ok"], 1)

    def test_download_403_blocked(self):
        import urllib.error
        e = self.apify_entry()
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError("u", 403, "x", {}, None)):
            cov = self.ing.run([e], ("instagram",))
        self.assertEqual(cov["instagram"]["status"], "blocked"); self.assertEqual(cov["instagram"]["reasons"], {"http_403": 1})


class CoverageTest(Base):
    def test_coverage_json_shape(self):
        with self.fake_ytdlp(): self.ing.run([self.entry(YT)], ("youtube", "tiktok"))
        cov = json.load(open(os.path.join(self.out, "coverage.json")))
        for p in ("youtube", "tiktok"):
            self.assertTrue({"queued", "attempted", "ok", "failed", "skipped", "cap_hit", "reasons", "status"} <= set(cov[p]))
            self.assertIsInstance(cov[p]["cap_hit"], bool); self.assertIn(cov[p]["status"], ("ok", "degraded", "blocked", "unsupported"))
        self.assertIn("youtube", I.table(cov))


class VolumeTest(Base):
    def rep(self, tags=("a", "b", "c", "d")): return {"slug": "fit", "hashtags": list(tags), "samples": []}

    def test_queues_up_to_8_tiktok_and_instagram_per_niche_with_apify(self):
        def tt(tag, n): return [{"url": f"https://www.tiktok.com/@u/video/{tag}{i}", "source": "apify"} for i in range(n)], {"ok": True}
        def ig(tag, n): return [{"item": {"url": f"https://www.instagram.com/reel/{tag}{i}/"}, "video_url": "https://cdn/x.mp4", "comments": []} for i in range(min(n, 5))], {"ok": True, "fetched": min(n, 5) + 2}
        with mock.patch.dict(os.environ, {"APIFY_TOKEN": "t"}), mock.patch.object(P, "tiktok_tag", side_effect=tt) as t, mock.patch.object(P, "instagram_media", side_effect=ig):
            q = self.ing.build_queue([self.rep()], per_platform=5, platforms=("tiktok", "instagram"))
        self.assertEqual(len([e for e in q if e["platform"] == "tiktok"]), 8); self.assertEqual(len([e for e in q if e["platform"] == "instagram"]), 8)
        self.assertEqual(t.call_args_list[0].args[1], 8)

    def test_without_apify_stays_at_per_platform(self):
        def tt(tag, n): return [{"url": f"https://www.tiktok.com/@u/video/{tag}{i}"} for i in range(n)], {"ok": True}
        with mock.patch.dict(os.environ, {}), mock.patch.object(P, "tiktok_tag", side_effect=tt):
            os.environ.pop("APIFY_TOKEN", None); q = self.ing.build_queue([self.rep()], per_platform=5, platforms=("tiktok",))
        self.assertEqual(len(q), 5)

    def test_youtube_listing_stops_after_3_consecutive_blocks(self):
        blocked = ([], {"ok": False, "reason": "yt-dlp failed: Sign in to confirm you're not a bot"})
        reps = [self.rep(("a", "b", "c", "d", "e")), {**self.rep(("f", "g")), "slug": "fit2"}]
        with mock.patch.object(P, "youtube_shorts", return_value=blocked) as ys:
            q = self.ing.build_queue(reps, per_platform=3, platforms=("youtube",))
        self.assertEqual(ys.call_count, 3); self.assertEqual(q, []); self.assertIn("youtube", self.ing.list_stopped)
        self.assertTrue(any("stopped after 3 consecutive blocks" in r for r in self.ing.list_reasons["youtube"]))

    def test_a_success_resets_the_block_streak(self):
        blocked = ([], {"ok": False, "reason": "HTTP 403 forbidden"}); good = ([{"url": "https://www.youtube.com/shorts/ok1"}], {"ok": True})
        seq = [blocked, blocked, good, blocked, blocked, blocked, good]
        with mock.patch.object(P, "youtube_shorts", side_effect=seq) as ys:
            self.ing.build_queue([self.rep(("a", "b", "c", "d", "e", "f", "g"))], per_platform=9, platforms=("youtube",))
        self.assertEqual(ys.call_count, 6)   # blocks 2, success, then 3 more -> stop before the 7th


if __name__ == "__main__": unittest.main()
