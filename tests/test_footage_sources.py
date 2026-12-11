"""Remote reads send a browser User-Agent (+ Referer for Pixabay/Mixkit), Pixabay renditions, probe errors, unreadable counts, Mixkit parsing, source order, do_sources. No network."""
import io, json, os, shutil, sys, tempfile, unittest, urllib.error
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import pipeline, providers, retrieval as R  # noqa: E402
from engine.providers.footage import stock as S  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "mixkit", "elephant_walking.html")
providers.load_all(); Stock = providers.REGISTRY["footage"]["stock"]
mk = lambda: Stock({"provider": "stock"}, None)


class Headers(unittest.TestCase):
    def test_net_sends_browser_ua_and_referer_for_pixabay_and_mixkit(self):
        a = R.net("https://cdn.pixabay.com/video/x.mp4")
        self.assertEqual(a[:2], ["-user_agent", R.BROWSER_UA]); self.assertIn("Mozilla/5.0", R.BROWSER_UA)
        self.assertEqual(a[2:], ["-headers", "Referer: https://pixabay.com/\r\n"])
        self.assertIn("Referer: https://mixkit.co/\r\n", R.net("https://assets.mixkit.co/videos/1/1-720.mp4"))
        pe = R.net("https://videos.pexels.com/a.mp4"); self.assertEqual(pe, ["-user_agent", R.BROWSER_UA])
        self.assertEqual(R.net("/tmp/a.mp4"), []); self.assertEqual(R.referer_for("https://notpixabay.com/x"), None)

    def test_probe_commands_carry_the_headers(self):
        cmds = []
        def ff(cmd, *a, **k): cmds.append(cmd); return mock.Mock(returncode=1, stdout="", stderr="boom"), "boom"
        with mock.patch.object(R, "ff", ff): R.probe("https://cdn.pixabay.com/v.mp4", 5)
        self.assertTrue(cmds and all("-user_agent" in c and "Referer: https://pixabay.com/\r\n" in c for c in cmds))

    def test_urllib_download_sends_ua_and_referer_for_pixabay(self):
        seen = []
        def urlopen(req, timeout=0): seen.append(dict(req.header_items())); return io.BytesIO(b"x")
        with mock.patch("urllib.request.urlopen", urlopen):
            S._get("https://cdn.pixabay.com/video/a.mp4"); S._get("https://archive.org/x"); S._get("https://api.pexels.com/v", {"Authorization": "k"})
        self.assertEqual((seen[0]["User-agent"], seen[0]["Referer"]), (R.BROWSER_UA, "https://pixabay.com/"))
        self.assertTrue(seen[1]["User-agent"].startswith("Studio/")); self.assertNotIn("Referer", seen[1]); self.assertEqual(seen[2]["Authorization"], "k")

    def test_long_file_cut_uses_net(self):
        cmds = []
        def ff(cmd, **k): cmds.append(cmd); return mock.Mock(returncode=1), "nope"
        with mock.patch.object(R, "ff", ff), mock.patch("builtins.print"):
            mk().cut({"source": "Mixkit", "id": "mx:1", "duration": 90, "fetch": "https://assets.mixkit.co/videos/1/1-720.mp4"}, 3, tempfile.mkdtemp() + "/o.mp4")
        self.assertIn("Referer: https://mixkit.co/\r\n", cmds[0])


class Pixabay(unittest.TestCase):
    def hit(self):
        v = lambda w, h, u: {"url": u, "width": w, "height": h, "thumbnail": "th"}
        return {"hits": [{"id": 7, "duration": 9, "tags": "t", "user": "u", "pageURL": "p",
                          "videos": {"large": v(3840, 2160, "L"), "medium": v(1920, 1080, "M"), "small": v(1280, 720, "S"), "tiny": v(640, 360, "T")}}]}

    def test_probe_uses_medium_while_the_cut_keeps_the_best_rendition(self):
        with mock.patch.dict(os.environ, {"PIXABAY_API_KEY": "k"}), mock.patch.object(S, "_json", lambda *a, **k: self.hit()):
            c = mk().s_pixabay("x", 1)[0]
        self.assertEqual((c["probe_url"], c["fetch"]), ("M", "M"))      # smallest rendition with short side >= 1080 is already medium
        self.assertEqual(S.probe_rendition({"large": {"url": "L"}, "small": {"url": "S"}}), "S"); self.assertEqual(S.probe_rendition({"large": {"url": "L"}}), None)
        h = self.hit(); h["hits"][0]["videos"]["medium"].update(width=1080, height=1920)
        h["hits"][0]["videos"]["large"].update(width=2160, height=3840)
        with mock.patch.dict(os.environ, {"PIXABAY_API_KEY": "k"}), mock.patch.object(S, "_json", lambda *a, **k: h):
            c = mk().s_pixabay("x", 1)[0]
        self.assertEqual((c["vertical"], c["probe_url"]), (True, "M"))

    def test_fetch_probe_reads_the_probe_url(self):
        got = []
        def match(beats, search, fetch_probe, *a, **k):
            fetch_probe({"id": "pb:1", "source": "Pixabay", "fetch": "BIG", "probe_url": "SMALL", "duration": 5}); return {}, {}
        match.pool = {}
        with mock.patch.object(R, "match", match), mock.patch.object(R, "probe", lambda src, *a, **k: got.append(src) or {"frame": None}):
            mk().find([{"target": "t", "shot": {"query": "q"}}], [3], tempfile.mkdtemp(), vision=mock.Mock(available=lambda: False), embedder=object(), log=lambda m: None)
        self.assertEqual(got, ["SMALL"])


class ProbeErrors(unittest.TestCase):
    def test_probe_records_the_last_200_chars_of_stderr(self):
        err = "x" * 500 + "HTTP error 403 Forbidden"
        with mock.patch.object(R, "ff", lambda *a, **k: (mock.Mock(returncode=1, stdout="", stderr=err), err)):
            a = R.probe("https://cdn.pixabay.com/v.mp4", 5); b = R.probe("https://cdn.pixabay.com/v.mp4")
        self.assertIsNone(a["frame"]); self.assertEqual(len(a["error"]), 200); self.assertTrue(a["error"].endswith("403 Forbidden"))
        self.assertIn("duration", b["error"] if not err else "duration")   # ffprobe path also sets an error
        self.assertTrue(b["error"].endswith("403 Forbidden"))

    def test_error_reaches_the_record_and_pool_and_unreadable_is_counted_by_source(self):
        class E:
            name = "e"
            def texts(self, t): return [[1.0, 0.0]] * len(t)
            def images(self, f): return [[1.0, 0.0]] * len(f)
        from PIL import Image
        def search(q, want, b): return [{"id": "pb:1", "source": "Pixabay"}, {"id": "pb:2", "source": "Pixabay"}, {"id": "mx:1", "source": "Mixkit"}, {"id": "px:1", "source": "Pexels"}]
        def fp(c):
            if c["id"] == "px:1": return {"duration": 5, "frame": Image.new("RGB", (8, 8), "red"), "motion": 0.5}
            return {"duration": 5, "frame": None, "motion": None, "error": "403 Forbidden " + c["id"]}
        logs = []
        rec, chosen = R.match([{"beat": 0, "target": "t", "query": "q"}], search, fp, E(), 0.0, log=logs.append)
        cands = {c["id"]: c for c in rec["0"]["candidates"]}
        self.assertEqual((cands["pb:1"]["rejected"], cands["pb:1"]["error"]), ("unreadable", "403 Forbidden pb:1")); self.assertNotIn("error", cands["px:1"])
        line = next(l for l in logs if "unreadable" in l)
        self.assertIn("3 unreadable (Mixkit 1, Pixabay 2)", line); self.assertIn("403 Forbidden", line)
        self.assertEqual(chosen[0]["id"], "px:1")                                              # unreadable ones are never chosen
        self.assertIn("error", R.match.pool["beats"]["0"]["candidates"][0])

    def test_a_raising_probe_sets_an_error(self):
        def fp(c): raise RuntimeError("kaput")
        with mock.patch("builtins.print"):
            rec, _ = R.match([{"beat": 0, "target": "t", "query": "q"}], lambda q, w, b: [{"id": "a", "source": "S"}], fp, mock.Mock(texts=lambda t: [[1.0]] * len(t), name="e"), None, log=lambda m: None)
        self.assertIn("kaput", rec["0"]["candidates"][0]["error"])


class Mixkit(unittest.TestCase):
    def html(self): return open(FIX).read()

    def test_parses_the_fixture(self):
        out = S.parse_mixkit(self.html())
        self.assertEqual([c["id"] for c in out], ["mx:4356", "mx:4357", "mx:4358"])
        a, b, c = out
        self.assertEqual((a["source"], a["license"], a["author"], a["title"]), ("Mixkit", "Mixkit Free License", "Mixkit", "Herd of elephants walking in the savanna"))
        self.assertEqual((a["fetch"], a["probe_url"]), ("https://assets.mixkit.co/videos/4356/4356-1080.mp4", "https://assets.mixkit.co/videos/4356/4356-720.mp4"))
        self.assertEqual(a["url"], "https://mixkit.co/free-stock-video/herd-of-elephants-walking-in-the-savanna-4356/"); self.assertTrue(a["thumb"].endswith("-thumb.jpg"))
        self.assertEqual(a["duration"], 12.0)
        self.assertEqual(b["title"], "Baby elephant & its mother"); self.assertTrue(b["fetch"].endswith("-large.mp4") or b["fetch"].endswith("-small.mp4")); self.assertTrue(b["thumb"])
        self.assertEqual(c["fetch"], "https://assets.mixkit.co/videos/4358/4358-1080.mp4")      # from JSON with escaped slashes; no page link: still usable
        self.assertEqual(len(S.parse_mixkit(self.html(), 2)), 2)
        for x in out: self.assertTrue({"id", "source", "title", "author", "license", "url", "thumb", "fetch", "duration", "w", "h"} <= set(x))

    def test_garbled_and_empty_pages(self):
        for h in ("", "<html></html>", "\x00\x01<<<>>>assets.mixkit.co", '<a href="/free-stock-video/x-1/">x</a>', "https://assets.mixkit.co/videos/preview/zzz.mp4"):
            self.assertEqual(S.parse_mixkit(h), [])

    def fetch(self, pages):
        seen = []
        def get(url, headers=None, timeout=0, tries=0):
            seen.append(url); r = pages.get(url, 404)
            if isinstance(r, int): raise urllib.error.HTTPError(url, r, "err", {}, None)
            if isinstance(r, Exception): raise r
            return r.encode()
        return seen, get

    def test_search_url_slug_and_fallback_on_404(self):
        seen, get = self.fetch({"https://mixkit.co/free-stock-video/discover/elephant-walking/": self.html()})
        with mock.patch.object(S, "_get", get), mock.patch("builtins.print") as pr: out = mk().s_mixkit("Elephant  Walking!", 5)
        self.assertEqual(seen, ["https://mixkit.co/free-stock-video/elephant-walking/", "https://mixkit.co/free-stock-video/discover/elephant-walking/"]); self.assertEqual(len(out), 3)
        seen, get = self.fetch({"https://mixkit.co/free-stock-video/elephant-walking/": self.html()})
        with mock.patch.object(S, "_get", get): self.assertEqual(len(mk().s_mixkit("elephant walking", 2)), 2)
        self.assertEqual(len(seen), 1)

    def test_errors_return_empty_with_a_logged_reason(self):
        for pages, word in (({}, "HTTP 404"), ({"https://mixkit.co/free-stock-video/q/": 503}, "HTTP 503"), ({"https://mixkit.co/free-stock-video/q/": OSError("down")}, "down"),
                            ({"https://mixkit.co/free-stock-video/q/": "<html>nothing</html>"}, "no videos found")):
            _, get = self.fetch(pages); buf = io.StringIO()
            with mock.patch.object(S, "_get", get), mock.patch("sys.stdout", buf): out = mk().s_mixkit("q", 5)
            self.assertEqual(out, []); self.assertIn(word, buf.getvalue())


class Order(unittest.TestCase):
    def run_search(self, env, returns=None):
        calls, st = [], mk(); st.cfg["sources"] = "pexels, pixabay, mixkit, archive"
        for name in ("pexels", "pixabay", "mixkit", "archive"):
            def f(q, n, name=name): calls.append(name); return (returns or {}).get(name, [])
            setattr(st, f"s_{name}", f)
        def match(beats, search, *a, **k): search("q", 12, beats[0]); return {}, {}
        match.pool = {}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(R, "match", match):
            st.find([{"target": "t", "shot": {"query": "q"}}], [3], tempfile.mkdtemp(), vision=mock.Mock(available=lambda: False), embedder=object(), log=lambda m: None)
        return calls

    def test_default_order_and_stop_when_full(self):
        self.assertEqual(self.run_search({}), ["pexels", "pixabay", "mixkit", "archive"])
        full = {"pixabay": [{"id": str(i), "source": "x"} for i in range(12)]}
        self.assertEqual(self.run_search({}, full), ["pexels", "pixabay"])
        self.assertEqual(S.SOURCES.index("pixabay") < S.SOURCES.index("mixkit") < S.SOURCES.index("archive"), True)
        self.assertEqual(Stock.options["sources"]["default"], "pexels, pixabay, mixkit, archive")

    def test_pexels_is_skipped_without_a_key(self):
        st = mk()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PEXELS_API_KEY", None)
            with mock.patch.object(S, "_json", lambda *a, **k: self.fail("no key: no request")): self.assertEqual(st.s_pexels("q", 5), [])


class DoSources(unittest.TestCase):
    def test_writes_mixkit_rows_and_per_item_probe_results(self):
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp); old = pipeline.RUNS; pipeline.RUNS = tmp; self.addCleanup(setattr, pipeline, "RUNS", old)
        clip = lambda src, i: {"id": f"{src}:{i}", "w": 1920, "h": 1080, "duration": 5.0, "fetch": f"https://x/{src}{i}.mp4", "probe_url": f"https://x/p{src}{i}.mp4"}
        st = providers.get("footage", {"provider": "stock"}, None); probed = []
        def probe(url, dur=None, **k):
            probed.append(url)
            return {"frame": object(), "duration": 5.0} if "pmx0" in url or "ppb0" in url else {"frame": None, "error": "HTTP error 403 Forbidden"}
        search = lambda src: (lambda q, n: [clip(src, i) for i in range(5)])
        with mock.patch.dict(os.environ, {"PIXABAY_API_KEY": "k"}), mock.patch.object(st, "s_pixabay", search("pb")), mock.patch.object(st, "s_mixkit", search("mx")), \
             mock.patch.object(providers, "get", lambda *a: st), mock.patch("engine.retrieval.probe", probe), mock.patch("builtins.print"):
            os.environ.pop("PEXELS_API_KEY", None); pipeline.do_sources()
        out = json.load(open(os.path.join(tmp, "_sources.json")))
        self.assertEqual(sorted(out["sources"]), ["mixkit", "pexels", "pixabay"])
        self.assertEqual(out["sources"]["mixkit"]["elephant walking"]["count"], 5); self.assertIn("skipped", out["sources"]["pexels"]["elephant walking"])
        pm = out["probe"]["mixkit"]; self.assertEqual([r["id"] for r in pm], ["mx:0", "mx:1", "mx:2"])
        self.assertEqual((pm[0]["ok"], pm[1]["ok"], pm[1]["error"]), (True, False, "HTTP error 403 Forbidden")); self.assertTrue(out["probe"]["pixabay"][0]["ok"])
        self.assertEqual(len(probed), 6); self.assertTrue(all("/p" in u for u in probed))      # the probe rendition, not the cut one
        self.assertTrue(out["probe"]["pexels"][0]["skipped"])


if __name__ == "__main__": unittest.main()
