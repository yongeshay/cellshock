"""OpenRouter free-model discovery and fallback in openai_compat. urllib.request.urlopen is faked; no network."""
import io, json, os, sys, unittest, urllib.error
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine.providers.brain import openai_compat as OC  # noqa: E402

OR = "https://openrouter.ai/api/v1"


def M(id, ins, ctx, outs=("text",)): return {"id": id, "context_length": ctx, "architecture": {"input_modalities": list(ins), "output_modalities": list(outs)}}


LISTING = {"data": [
    M("a/vis-small:free", ["text", "image"], 8000), M("b/vis-big:free", ["text", "image"], 128000), M("c/vis-big2:free", ["text", "image"], 128000),
    M("d/text-only:free", ["text"], 64000), M("e/paid-vis", ["text", "image"], 999999), M("f/image-gen:free", ["text", "image"], 5000, ("image",)),
    M("g/text-mid:free", ["text"], 32000), M("h/text-low:free", ["text"], 4000)]}


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): pass


class Fake:
    def __init__(self, dead=(), listing=LISTING, list_error=False):
        self.dead, self.listing, self.list_error, self.calls, self.lists = set(dead), listing, list_error, [], 0
    def __call__(self, req, timeout=None):
        url = req.full_url
        if url.endswith("/models"):
            self.lists += 1
            if self.list_error: raise urllib.error.URLError("down")
            return Resp(json.dumps(self.listing).encode())
        model = json.loads(req.data)["model"]; self.calls.append(model)
        if model in self.dead:
            raise urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO(b'{"error":{"message":"This model is unavailable for free. The paid version is available now"}}'))
        return Resp(json.dumps({"choices": [{"message": {"content": "ok:" + model + " {}"}}]}).encode())


class T(unittest.TestCase):
    def setUp(self):
        OC._DEAD.clear(); OC._LISTINGS.clear(); self.addCleanup(OC._DEAD.clear); self.addCleanup(OC._LISTINGS.clear)
        e = mock.patch.dict(os.environ, {"OPENAI_COMPAT_API_KEY": "k"}); e.start(); self.addCleanup(e.stop)

    def run_with(self, fake):
        p = mock.patch("urllib.request.urlopen", fake); p.start(); self.addCleanup(p.stop); return fake

    def prov(self, base=OR, **cfg):
        return OC.OpenAICompat({"base_url": base, "vision_model": "x/gone:free", "research_model": "x/gone:free", "writer_model": "x/gone:free", **cfg}, None)

    def test_discovery_order_and_filters(self):
        self.run_with(Fake())
        self.assertEqual(OC.free_models(OR, "k", True), ["b/vis-big:free", "c/vis-big2:free", "a/vis-small:free"])
        self.assertEqual(OC.free_models(OR, "k", False), ["b/vis-big:free", "c/vis-big2:free", "d/text-only:free", "g/text-mid:free", "a/vis-small:free", "h/text-low:free"])

    def test_listing_fetched_once(self):
        f = self.run_with(Fake()); OC.free_models(OR, "k", True); OC.free_models(OR, "k", False); self.assertEqual(f.lists, 1)

    def test_listing_error_returns_empty(self):
        self.run_with(Fake(list_error=True)); self.assertEqual(OC.free_models(OR, "k", True), [])
        OC._LISTINGS.clear(); self.run_with(Fake(listing={"nope": 1})); self.assertEqual(OC.free_models(OR, "k", False), [])

    def test_non_openrouter_no_discovery(self):
        f = self.run_with(Fake(dead={"x/gone:free"})); self.assertEqual(OC.free_models("http://localhost:11434/v1", "k", True), []); self.assertEqual(f.lists, 0)
        p = self.prov(base="https://api.groq.com/openai/v1")
        with self.assertRaises(SystemExit): p.look("q", [b"x"])
        self.assertEqual(f.lists, 0); self.assertEqual(f.calls, ["x/gone:free"])

    def test_look_falls_back_and_remembers_dead(self):
        f = self.run_with(Fake(dead={"x/gone:free"})); p = self.prov()
        self.assertEqual(p.look("q", [b"x"]), "ok:b/vis-big:free {}"); self.assertEqual(p.last_model, "b/vis-big:free")
        self.assertEqual(f.calls, ["x/gone:free", "b/vis-big:free"])
        f.calls.clear(); p.look("q", [b"x"]); self.assertEqual(f.calls, ["b/vis-big:free"])   # dead model not retried

    def test_ask_uses_text_models_and_configured_first_when_alive(self):
        f = self.run_with(Fake(dead={"x/gone:free"})); p = self.prov(writer_model="x/ok:free")
        self.assertEqual(p.ask("s", "p"), "ok:x/ok:free {}"); self.assertEqual(p.last_model, "x/ok:free"); self.assertEqual(f.lists, 0)
        self.assertEqual(self.prov().ask("s", "p", role="research"), "ok:b/vis-big:free {}")

    def test_max_four_tries(self):
        dead = {"x/gone:free"} | {m["id"] for m in LISTING["data"]}
        f = self.run_with(Fake(dead=dead)); p = self.prov()
        with self.assertRaises(SystemExit): p.ask("s", "p", role="research")
        self.assertEqual(len(f.calls), 4); self.assertEqual(f.calls[0], "x/gone:free")

    def test_400_not_free_counts_as_gone(self):
        self.assertTrue(OC._model_gone(400, "model is not free")); self.assertTrue(OC._model_gone(404, "")); self.assertFalse(OC._model_gone(400, "bad json")); self.assertFalse(OC._model_gone(429, "unavailable"))


if __name__ == "__main__": unittest.main()
