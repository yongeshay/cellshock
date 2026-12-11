import io, json, os, unittest, urllib.error
from unittest import mock
from engine.providers.brain import gemini

DAILY = json.dumps({"error": {"code": 429, "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})
MINUTE = json.dumps({"error": {"code": 429, "details": [{"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}})
OK = json.dumps({"candidates": [{"content": {"parts": [{"text": '{"best": 1}'}]}}]}).encode()
DEAD = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest"]
LITE = "gemini-flash-lite-latest"


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


class Base(unittest.TestCase):
    def setUp(self):
        gemini.EXHAUSTED.clear()
        self.errors = {}; self.requested = []; self.sleeps = []
        env = mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}); env.start(); self.addCleanup(env.stop)
        os.environ.pop("BRAIN_NO_RETRY", None)
        for p in (mock.patch("urllib.request.urlopen", self.fake), mock.patch("time.sleep", self.sleeps.append), mock.patch("builtins.print")):
            p.start(); self.addCleanup(p.stop)
        self.addCleanup(gemini.EXHAUSTED.clear)
        self.g = gemini.Gemini({}, None)

    def fake(self, req, timeout=None):
        model = req.full_url.split("/models/")[1].split(":")[0]
        self.requested.append(model)
        if model in self.errors:
            code, body = self.errors[model]
            raise urllib.error.HTTPError(req.full_url, code, "err", {}, io.BytesIO(body.encode()))
        return Resp(OK)

    def kill(self, models, body=DAILY):
        for m in models: self.errors[m] = (429, body)


class AskTests(Base):
    def test_daily_429_skips_to_lite_without_sleep_and_remembers(self):
        self.kill(DEAD)
        self.assertEqual(self.g.ask("s", "p"), '{"best": 1}')
        self.assertEqual(self.sleeps, [])
        self.assertEqual(self.requested, DEAD + [LITE])
        self.assertEqual(gemini.EXHAUSTED, set(DEAD))
        self.requested.clear()
        self.g.ask("s", "p")
        self.assertEqual(self.requested, [LITE])
        self.assertEqual(self.sleeps, [])

    def test_per_minute_429_still_waits(self):
        self.kill(DEAD, MINUTE)
        self.g.ask("s", "p")
        self.assertTrue(self.sleeps)
        self.assertEqual(gemini.EXHAUSTED, set())

    def test_all_exhausted_exits_without_sleep(self):
        self.kill(DEAD + [LITE])
        with self.assertRaises(SystemExit) as c: self.g.ask("s", "p")
        self.assertIn("daily free quota of every model", str(c.exception))
        self.assertEqual(self.sleeps, [])
        self.requested.clear()
        with self.assertRaises(SystemExit): self.g.ask("s", "p")
        self.assertEqual(self.requested, [])


class ImageTests(Base):
    def test_look_skips_exhausted(self):
        gemini.EXHAUSTED.update(DEAD)
        self.g.look("q", [b"x"])
        self.assertEqual(self.requested, [LITE])

    def test_look_marks_daily(self):
        self.kill(DEAD)
        self.g.look("q", [b"x"])
        self.assertEqual(self.sleeps, [])
        self.assertEqual(gemini.EXHAUSTED, set(DEAD))

    def test_pick_image_skips_exhausted(self):
        gemini.EXHAUSTED.update(DEAD)
        self.assertEqual(self.g.pick_image("q", [b"x", b"y"]), 1)
        self.assertEqual(self.requested, [LITE])

    def test_all_exhausted(self):
        gemini.EXHAUSTED.update(gemini.MODELS)
        with self.assertRaises(SystemExit): self.g.look("q", [b"x"])
        with self.assertRaises(SystemExit): self.g.pick_image("q", [b"x"])
        self.assertEqual(self.requested, [])


if __name__ == "__main__":
    unittest.main()
