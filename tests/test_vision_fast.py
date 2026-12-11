"""openai_compat's own retry (kept in the tree for switching back; Claude is the only default provider). The Vision failover tests that used to live here
(one attempt per provider, quota exhaustion, the time shim) are gone: see tests/test_claude_only.py. No network."""
import io, json, os, sys, unittest, urllib.error
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import providers  # noqa: E402


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def http_error(code, body="{}"): return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(body.encode()))


class RealProviders(unittest.TestCase):
    """The real openai_compat class with the HTTP call faked."""
    def setUp(self):
        self.slept = []
        for p in (mock.patch("time.sleep", self.slept.append), mock.patch.dict(os.environ, {"OPENAI_COMPAT_API_KEY": "k"})):
            p.start(); self.addCleanup(p.stop)
        os.environ.pop("BRAIN_NO_RETRY", None); providers.load_all()

    def test_openai_compat_ask_retries_by_default_but_not_with_retries_0_or_no_retry_env(self):
        calls = []
        def fake(req, timeout=None): calls.append(1); raise http_error(429)
        oc = providers.get("brain", {"provider": "openai_compat", "base_url": "https://x/v1", "research_model": "m", "writer_model": "m"}, None)
        with mock.patch("urllib.request.urlopen", fake):
            with self.assertRaises(SystemExit): oc.ask("s", "p")
            self.assertEqual((len(calls), self.slept), (5, [30, 60, 90, 120]))                                  # as before for every other caller
            calls.clear(); self.slept.clear()
            with self.assertRaises(SystemExit): oc.ask("s", "p", retries=0)
            self.assertEqual((len(calls), self.slept), (1, []))
            with mock.patch.dict(os.environ, {"BRAIN_NO_RETRY": "1"}):
                calls.clear()
                with self.assertRaises(SystemExit): oc.ask("s", "p")
                self.assertEqual((len(calls), self.slept), (1, []))
            calls.clear()
            def fake400(req, timeout=None):
                calls.append(json.loads(req.data).get("response_format"))
                if len(calls) == 1: raise http_error(400, "no json mode")
                return Resp(json.dumps({"choices": [{"message": {"content": "{\"hi\": 1}"}}]}).encode())
            with mock.patch("urllib.request.urlopen", fake400): self.assertEqual(oc.ask("s", "p", json_mode=True, retries=0), "{\"hi\": 1}")   # the json-mode fallback still works with one attempt
            self.assertEqual(calls, [{"type": "json_object"}, None])


if __name__ == "__main__":
    unittest.main()
