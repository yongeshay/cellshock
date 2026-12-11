"""openai_compat reads odd model replies (content None + reasoning, list parts, fences) and skips models without JSON. No network."""
import io, json, os, sys, unittest, urllib.error
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine.providers.brain import openai_compat as OC  # noqa: E402
from engine import confirm as C  # noqa: E402

OR = "https://openrouter.ai/api/v1"
def M(id, ins, ctx): return {"id": id, "context_length": ctx, "architecture": {"input_modalities": ins, "output_modalities": ["text"]}}
LISTING = {"data": [M("b/v1:free", ["text", "image"], 3), M("c/v2:free", ["text", "image"], 2), M("d/v3:free", ["text", "image"], 1), M("e/v4:free", ["text", "image"], 0), M("f/v5:free", ["text", "image"], -1)]}


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): pass


class Fake:
    """messages: {model: message dict}; models not listed answer with valid JSON content. bad400: HTTP 400 while response_format is sent."""
    def __init__(self, messages=None, bad400=False):
        self.messages, self.bad400, self.bodies = messages or {}, bad400, []
    def __call__(self, req, timeout=None):
        if req.full_url.endswith("/models"): return Resp(json.dumps(LISTING).encode())
        body = json.loads(req.data); self.bodies.append(body)
        if self.bad400 and "response_format" in body:
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b'{"error":"response_format unsupported"}'))
        msg = self.messages.get(body["model"], {"content": '{"ok": 1}'})
        return Resp(json.dumps({"choices": [{"message": msg}]}).encode())
    @property
    def models(self): return [b["model"] for b in self.bodies]


class T(unittest.TestCase):
    def setUp(self):
        OC._DEAD.clear(); OC._LISTINGS.clear(); self.addCleanup(OC._DEAD.clear); self.addCleanup(OC._LISTINGS.clear)
        e = mock.patch.dict(os.environ, {"OPENAI_COMPAT_API_KEY": "k", "BRAIN_NO_RETRY": "1"}); e.start(); self.addCleanup(e.stop)
        self.err = io.StringIO(); q = mock.patch("sys.stderr", self.err); q.start(); self.addCleanup(q.stop)

    def go(self, fake):
        p = mock.patch("urllib.request.urlopen", fake); p.start(); self.addCleanup(p.stop)
        return OC.OpenAICompat({"base_url": OR, "vision_model": "b/v1:free", "research_model": "b/v1:free", "writer_model": "b/v1:free"}, None)

    def test_content_none_reasoning_json(self):
        f = Fake({"b/v1:free": {"content": None, "reasoning": 'thinking... {"score": 0.9}'}}); p = self.go(f)
        self.assertEqual(C.parse(p.look("q", [b"x"]))["score"], 0.9); self.assertEqual(f.models, ["b/v1:free"])
        f = Fake({"b/v1:free": {"content": "", "reasoning_content": '{"a": 1}'}}); p = self.go(f)
        self.assertEqual(json.loads(p.ask("s", "p", json_mode=True)), {"a": 1})

    def test_list_of_parts(self):
        p = self.go(Fake({"b/v1:free": {"content": [{"type": "text", "text": '{"sco'}, {"type": "text", "text": 're": 0.5}'}]}}))
        self.assertEqual(json.loads(p.look("q", [b"x"])), {"score": 0.5})

    def test_fenced_with_prose(self):
        p = self.go(Fake({"b/v1:free": {"content": 'Sure! Here {you} go:\n```json\n{"score": 0.7, "seen": "a {b}"}\n```\nHope it helps'}}))
        self.assertEqual(C.parse(p.look("q", [b"x"]))["score"], 0.7)

    def test_no_json_tries_next_and_logs(self):
        f = Fake({"b/v1:free": {"content": "I see a\ncat, no json here", "reasoning": None}}); p = self.go(f)
        self.assertEqual(json.loads(p.look("q", [b"x"])), {"ok": 1}); self.assertEqual(f.models, ["b/v1:free", "c/v2:free"]); self.assertEqual(p.last_model, "c/v2:free")
        self.assertIn("OpenRouter b/v1:free: reply had no JSON: I see a cat, no json here", self.err.getvalue())
        self.assertEqual(self.err.getvalue().count("\n"), 1)

    def test_ask_json_mode_no_json_next(self):
        f = Fake({"b/v1:free": {"content": None}}); p = self.go(f)
        self.assertEqual(json.loads(p.ask("s", "p", json_mode=True)), {"ok": 1}); self.assertEqual(f.models, ["b/v1:free", "c/v2:free"])

    def test_all_candidates_without_json(self):
        f = Fake({m["id"]: {"content": "nope"} for m in LISTING["data"]}); p = self.go(f)
        with self.assertRaises(SystemExit) as cm: p.look("q", [b"x"])
        self.assertEqual(str(cm.exception), "no OpenRouter model returned JSON (b/v1:free, c/v2:free, d/v3:free, e/v4:free)"); self.assertEqual(len(f.models), 4)

    def test_response_format_sent_and_400_retried_without(self):
        f = Fake(); self.go(f).look("q", [b"x"]); self.assertEqual(f.bodies[0]["response_format"], {"type": "json_object"}); self.assertEqual(f.bodies[0]["max_tokens"], 4000)
        f = Fake(bad400=True); p = self.go(f); self.assertEqual(json.loads(p.look("q", [b"x"])), {"ok": 1})
        self.assertEqual(["response_format" in b for b in f.bodies], [True, False]); self.assertEqual(f.models, ["b/v1:free"] * 2)

    def test_confirm_json_helper(self):
        self.assertEqual(C._json('```json\n{"a": {"b": [1, {"c": "}"}]}}\n```'), {"a": {"b": [1, {"c": "}"}]}})
        self.assertEqual(C._json('x {not json} then {"k": 1} tail {"z": 2}'), {"k": 1}); self.assertEqual(C._json({"q": 1}), {"q": 1})
        for bad in ("no json at all", "", None, "{unclosed"):
            with self.assertRaises(ValueError) as cm: C._json(bad)
            self.assertIn("reply had no JSON object", str(cm.exception))
        with self.assertRaises(ValueError): C.parse("nothing")


if __name__ == "__main__": unittest.main()
