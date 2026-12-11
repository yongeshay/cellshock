"""engine/autoloop/teardown: vtt parsing, cut stats, hook extraction, comment clustering, audio_trending, velocity, brief shape, no overwrite, budget stop, ASR fallback. No network."""
import json, os, shutil, subprocess, tempfile, unittest
from unittest import mock

from engine import usage
from engine.autoloop import teardown as T, budget as B

FX = os.path.join(os.path.dirname(__file__), "fixtures", "autoloop", "teardown")
def rd(p):
    with open(p) as fh: return fh.read()
def fxj(n): return json.loads(rd(os.path.join(FX, n)))

SCENES = [{"text": f"Line number {i} about the thing.", "shot": {"query": f"query {i}", "alts": ["a", "b"], "science": False}, "target": f"a gloved hand holding item{i}", "subject": f"item{i}"} for i in range(6)]
REPLY = {"niche_fit": 0.8, "audience": "busy adults", "structure": {"beats": ["hook", "tip", "cta"], "cta": "comment"}, "why_viral": "fast pacing and a promise",
         "reusable_brief": {"angle": "our angle", "hook": "Here is a faster way.", "beats": ["a", "b"], "scenes": SCENES, "why_viral": "promise then proof"}}


class Brain:
    """Stand-in brain: fixed JSON, records usage like the real one."""
    def __init__(self, reply=None, fail=None):
        self.reply = REPLY if reply is None else reply; self.fail = fail; self.calls = []
    def ask_json(self, system, prompt, role="write", purpose=None, max_tokens=0, **kw):
        self.calls.append(("ask", role, purpose, prompt))
        if self.fail == purpose: raise SystemExit("Claude API error 500")
        if purpose == "comment_clusters":
            usage.record("claude", "claude-haiku-5-5", 1000, 300, purpose=purpose)
            return {"clusters": [{"theme": f"t{i}", "count": i, "examples": ["a", "b", "c"]} for i in range(8)]}
        usage.record("claude", "claude-sonnet-5-5", 2000, 1300, purpose=purpose)
        return json.loads(json.dumps(self.reply))
    def look(self, prompt, images, role="classify", purpose=None, max_tokens=0):
        self.calls.append(("look", role, purpose, len(images)))
        if self.fail == purpose: raise SystemExit("Claude API error 500")
        usage.record("claude", "claude-haiku-5-5", 1200, 150, purpose=purpose)
        return '{"visual": "a person on a mat", "overlay_text": "STOP"}'


def make_mp4(path):
    """3 s clip: red, blue, green 1 s each (2 hard cuts) with a sine track."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:r=10:d=1", "-f", "lavfi", "-i", "color=c=blue:s=160x120:r=10:d=1",
                    "-f", "lavfi", "-i", "color=c=green:s=160x120:r=10:d=1", "-f", "lavfi", "-i", "sine=f=300:d=3", "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0[v]",
                    "-map", "[v]", "-map", "3:a", "-shortest", "-pix_fmt", "yuv420p", path], check=True)


class Base(unittest.TestCase):
    def setUp(self):
        usage.reset(); self.addCleanup(usage.reset)
        self.root = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.root, True)
        self.P = T.paths(self.root)
        for d in ("videos", "teardowns", "niches", "media", "subs"): os.makedirs(os.path.join(self.P["data"], d), exist_ok=True)
        self.ledger = B.Ledger(os.path.join(self.P["data"], "ledger.json"))
        shutil.copy(os.path.join(FX, "sample.vtt"), os.path.join(self.P["data"], "subs", "h1.vtt"))
        make_mp4(os.path.join(self.P["data"], "media", "h1.mp4"))
        self.v = fxj("video.json"); self.save(self.v)

    def save(self, v):
        json.dump(v, open(os.path.join(self.P["videos"], v["hash"] + ".json"), "w"))

    def out(self, h="h1"): return json.load(open(os.path.join(self.P["teardowns"], h + ".json")))


class PureTest(unittest.TestCase):
    def test_vtt_parsing(self):
        segs = T.parse_vtt(rd(os.path.join(FX, "sample.vtt")))
        self.assertEqual([s["text"] for s in segs], ["Stop scrolling right now", "this one trick saves hours", "Tell me in the comments"])   # tags, ids, rolling repeats gone
        self.assertEqual((segs[0]["start"], segs[0]["end"]), (0.2, 1.4)); self.assertEqual(segs[2]["start"], 4.0)
        self.assertEqual(T.segments_text(segs), "Stop scrolling right now this one trick saves hours Tell me in the comments")

    def test_hook_text_is_first_two_seconds(self):
        segs = T.parse_vtt(rd(os.path.join(FX, "sample.vtt")))
        self.assertEqual(T.hook_text(segs), "Stop scrolling right now this one trick saves hours")
        self.assertEqual(T.hook_text(segs, 1.0), "Stop scrolling right now"); self.assertEqual(T.hook_text([]), "")

    def test_velocity_maths(self):
        v = {"views": 100000, "followers": 5000, "upload_ts": 1000000}
        self.assertEqual(T.velocity({**v, "fetched_at": 1000000 + 10 * 3600}), (10000.0, 2.0))
        self.assertEqual(T.velocity({**v, "followers": 10}, now=1000000 + 10 * 3600), (10000.0, 10.0))   # follower floor 1000
        self.assertEqual(T.velocity({**v, "views": 600}, now=1000000 + 60), (600.0, 0.12))             # age floored at 1 h
        self.assertEqual(T.velocity({**v, "fetched_at": "1970-01-12T23:46:40+00:00"}), (10000.0, 2.0))      # ISO fetched_at, 10 h after upload
        self.assertEqual(T.velocity({"followers": 5}), (None, None))

    def test_brief_shape(self):
        b = T.valid_brief(json.loads(json.dumps(REPLY["reusable_brief"])), "n", "u")
        self.assertEqual(set(b), {"angle", "hook", "beats", "scenes", "niche", "source_urls", "why_viral"}); self.assertEqual(b["source_urls"], ["u"])
        self.assertTrue(5 <= len(b["scenes"]) <= 7)
        from engine import retrieval
        for s in b["scenes"]:
            self.assertEqual(set(s), {"text", "shot", "target", "subject"}); self.assertEqual(set(s["shot"]), {"query", "alts", "science"})
            self.assertTrue(retrieval.subject_ok(s["target"], s["subject"])); self.assertLessEqual(len(s["target"].split()), 12)

    def test_brief_repairs_and_rejects(self):
        r = json.loads(json.dumps(REPLY["reusable_brief"])); r["scenes"] = r["scenes"] + r["scenes"]; r["scenes"][0]["target"] = "a gloved hand"
        b = T.valid_brief(r); self.assertEqual(len(b["scenes"]), 7); self.assertIn("item0", b["scenes"][0]["target"])        # subject put into target; extra scenes cut
        r["scenes"] = r["scenes"][:3]
        with self.assertRaises(T.ModelFailure): T.valid_brief(r)
        with self.assertRaises(T.ModelFailure): T.valid_brief("nope")

    def test_cut_stats(self):
        d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, d, True); p = os.path.join(d, "a.mp4"); make_mp4(p)
        st = T.cut_stats(p)
        self.assertEqual((st["count"], st["shots"]), (2, 3)); self.assertAlmostEqual(st["pacing_s"], 1.0, delta=0.1); self.assertAlmostEqual(st["per_min"], 40.0, delta=3)


class AudioTrendingTest(Base):
    def test_rules(self):
        v = self.v
        self.assertTrue(not T.audio_trending(v, self.root))                                                         # only this video uses it
        self.save({**v, "hash": "h2", "music": {"id": "m1", "title": "other"}}); self.assertTrue(T.audio_trending(v, self.root))   # same id, same niche
        os.remove(os.path.join(self.P["videos"], "h2.json"))
        self.save({**v, "hash": "h3", "music": {"id": None, "title": "sunny  BEAT!"}}); self.assertTrue(T.audio_trending(v, self.root))   # title match, normalised
        os.remove(os.path.join(self.P["videos"], "h3.json"))
        self.save({**v, "hash": "h4", "niche": "Other"}); self.assertFalse(T.audio_trending(v, self.root))          # other niche does not count
        os.remove(os.path.join(self.P["videos"], "h4.json"))
        json.dump({"top_music": [{"title": "Sunny Beat", "artist": "DJ X", "uses": 4}]}, open(os.path.join(self.P["niches"], "home-fitness.json"), "w"))
        self.assertTrue(T.audio_trending(v, self.root))                                                             # niche report
        self.assertIsNone(T.audio_trending({**v, "music": None}, self.root))


class RunTest(Base):
    def run_td(self, brain=None, **kw):
        with mock.patch.object(T, "fetch_asr_model", side_effect=OSError("offline")):
            return T.run(self.root, brain=brain or Brain(), ledger=self.ledger, now=1765100000, **kw)

    def test_full_teardown(self):
        brain = Brain(); r = self.run_td(brain)
        self.assertEqual((r["done"], r["errors"]), (1, 0)); t = self.out()
        self.assertEqual((t["hash"], t["url"], t["platform"], t["niche"], t["transcript_source"]), ("h1", self.v["url"], "youtube", "Home Fitness", "subs"))
        self.assertIn("Stop scrolling right now", t["transcript"]); self.assertEqual(t["hook"]["text"], "Stop scrolling right now this one trick saves hours")
        self.assertEqual((t["hook"]["visual"], t["hook"]["overlay_text"]), ("a person on a mat", "STOP"))
        self.assertEqual(t["cuts"]["count"], 2); self.assertEqual((t["niche_fit"], t["audience"], t["structure"]["cta"]), (0.8, "busy adults", "comment"))
        self.assertEqual(len(t["reusable_brief"]["scenes"]), 6); self.assertFalse(t["audio_trending"])
        self.assertEqual(t["velocity"], round(100000 / ((1765036000 - 1765000000) / 3600), 3))
        self.assertEqual([c[:3] for c in brain.calls], [("look", "classify", "hook_visual"), ("ask", "classify", "comment_clusters"), ("ask", "write", "teardown_brief")])
        self.assertEqual(brain.calls[0][3], 3)                                                                       # three frames
        self.assertEqual(t["cost"]["calls"], 3); self.assertAlmostEqual(t["cost"]["est_usd"], usage.est_usd("claude-haiku-5-5", 1200, 150) + usage.est_usd("claude-haiku-5-5", 1000, 300) + usage.est_usd("claude-sonnet-5-5", 2000, 1300), places=6)
        self.assertGreater(self.ledger.status()["spend_usd"], 0)
        self.assertLessEqual(len(t["comment_clusters"]), 6); self.assertTrue(all(len(c["examples"]) <= 2 for c in t["comment_clusters"]))

    def test_comment_clustering_skipped_when_empty(self):
        brain = Brain()
        self.assertEqual(T.comment_clusters(brain, self.ledger, []), []); self.assertEqual(brain.calls, [])
        self.save({**self.v, "comments": []}); self.run_td(brain)
        self.assertEqual(self.out()["comment_clusters"], []); self.assertEqual([c[2] for c in brain.calls], ["hook_visual", "teardown_brief"])

    def test_never_overwrite_without_redo(self):
        self.run_td(); dest = os.path.join(self.P["teardowns"], "h1.json"); first = rd(dest)
        brain = Brain(); r = self.run_td(brain); self.assertEqual((r["done"], r["skipped"], brain.calls), (0, 1, []))
        self.assertEqual(rd(dest), first)
        json.dump({"hash": "h1", "marker": 1}, open(dest, "w")); r = self.run_td(Brain()); self.assertEqual((r["done"], r["skipped"]), (0, 1)); self.assertIn("marker", self.out())
        r = self.run_td(Brain(), redo=True); self.assertEqual(r["done"], 1); self.assertNotIn("marker", self.out())

    def test_model_failure_continues_and_retries(self):
        v2 = {**self.v, "hash": "h2", "url": "https://example.com/v/2"}; self.save(v2)
        r = self.run_td(Brain(fail="comment_clusters")); self.assertEqual((r["done"], r["errors"]), (0, 2))
        self.assertIn("error", self.out("h1")); self.assertIn("error", self.out("h2"))             # both attempted: the loop continued
        r = self.run_td(Brain()); self.assertEqual((r["done"], r["skipped"]), (2, 0)); self.assertNotIn("error", self.out("h1"))   # errored ones are retried

    def test_limit(self):
        self.save({**self.v, "hash": "h2"}); r = self.run_td(limit=1); self.assertEqual(r["done"], 1)

    def test_budget_stop(self):
        self.save({**self.v, "hash": "h2"})
        led = B.Ledger(os.path.join(self.P["data"], "ledger.json"), caps={"spend_usd": 0.01}); led.note_spend(0.0095)
        with mock.patch.object(T, "fetch_asr_model", side_effect=OSError):
            r = T.run(self.root, brain=Brain(), ledger=led, now=1765100000)
        self.assertTrue(r["budget_stop"]); self.assertEqual(r["done"], 0)
        self.assertEqual(os.listdir(self.P["teardowns"]), [])                                       # nothing written for the video it hit, run stopped

    def test_asr_fallback_none_when_model_cannot_be_fetched(self):
        self.save({**self.v, "subs": None})
        self.run_td(); t = self.out()
        self.assertEqual((t["transcript"], t["transcript_source"], t["hook"]["text"]), ("", "none", ""))
        self.assertNotIn("error", t)

    def test_asr_used_when_available(self):
        self.save({**self.v, "subs": None})
        with mock.patch.object(T, "asr_segments", return_value=[{"start": 0, "end": 2, "text": "hello there"}, {"start": 2, "end": 3, "text": "more"}]):
            T.run(self.root, brain=Brain(), ledger=self.ledger, now=1765100000)
        t = self.out(); self.assertEqual((t["transcript_source"], t["transcript"], t["hook"]["text"]), ("asr", "hello there more", "hello there"))


class SceneShapeTest(Base):
    def reply(self, **brief_over):
        r = json.loads(json.dumps(REPLY)); r["reusable_brief"].update(brief_over); return r

    def run_td(self, brain):
        with mock.patch.object(T, "fetch_asr_model", side_effect=OSError("offline")):
            return T.run(self.root, brain=brain, ledger=self.ledger, now=1765100000)

    def test_max_tokens_5000_for_brief(self):
        seen = []
        class B2(Brain):
            def ask_json(self, system, prompt, role="write", purpose=None, max_tokens=0, **kw):
                seen.append((purpose, max_tokens)); return super().ask_json(system, prompt, role, purpose, max_tokens, **kw)
        self.run_td(B2()); self.assertIn(("teardown_brief", 5000), seen)

    def test_shots_key_and_alternate_names(self):
        alt = [{"line": f"Line number {i} about the thing.", "shot": f"query {i}", "target": f"a gloved hand holding item{i}", "subject": f"item{i}"} for i in range(3)] + \
              [{"narration": f"Another line {i} here.", "stock_query": f"query b{i}", "target": f"hand with thing{i}", "subject": f"thing{i}"} for i in range(2)] + \
              [{"text": "Nested style line.", "shot": {"stock_query": "wide gym", "alts": ["a"]}, "target": "wide gym floor", "subject": "gym"}]
        r = self.reply(); del r["reusable_brief"]["scenes"]; r["reusable_brief"]["shots"] = alt
        b = T.valid_brief(r["reusable_brief"]); self.assertEqual(len(b["scenes"]), 6)
        self.assertEqual((b["scenes"][0]["text"], b["scenes"][0]["shot"]["query"]), ("Line number 0 about the thing.", "query 0"))
        self.assertEqual((b["scenes"][3]["text"], b["scenes"][3]["shot"]["query"]), ("Another line 0 here.", "query b0")); self.assertEqual(b["scenes"][5]["shot"]["query"], "wide gym")

    def test_voice_key_scenes_pass_and_keep_text(self):
        voice = [{"voice": f"Same age, same house line {i}.", "shot": {"query": f"query {i}", "alts": ["a", "b"], "science": False}, "target": f"a gloved hand holding item{i}", "subject": f"item{i}"} for i in range(6)]
        r = self.reply(); r["reusable_brief"]["scenes"] = voice
        b = T.valid_brief(r["reusable_brief"]); self.assertEqual(len(b["scenes"]), 6)
        self.assertEqual([s["text"] for s in b["scenes"]], [f"Same age, same house line {i}." for i in range(6)])
        self.assertEqual(set(b["scenes"][0]), {"text", "shot", "target", "subject"})
        res = self.run_td(Brain(r)); self.assertEqual((res["done"], res["errors"]), (1, 0))
        self.assertEqual(self.out()["reusable_brief"]["scenes"][2]["text"], "Same age, same house line 2.")

    def test_voiceover_key_scenes_work(self):
        vo = [{"voiceover": f"Voiceover line {i} here.", "shot": {"query": f"query {i}"}, "target": f"a gloved hand holding item{i}", "subject": f"item{i}"} for i in range(5)]
        r = self.reply(); r["reusable_brief"]["scenes"] = vo
        b = T.valid_brief(r["reusable_brief"]); self.assertEqual(len(b["scenes"]), 5)
        self.assertEqual(b["scenes"][4]["text"], "Voiceover line 4 here.")

    def test_text_key_wins_over_voice_key(self):
        s = {"text": "Real line.", "voice": "Other line.", "shot": {"query": "q"}, "target": "a hand holding item", "subject": "item"}
        self.assertEqual(T._scene_of(s)["text"], "Real line.")

    def test_teardown_prompt_says_text_key(self):
        prompts = []
        class B4(Brain):
            def ask_json(self, system, prompt, role="write", purpose=None, max_tokens=0, **kw):
                if purpose == "teardown_brief": prompts.append(prompt)
                return super().ask_json(system, prompt, role, purpose, max_tokens, **kw)
        self.run_td(B4()); self.assertIn('spoken line goes in "text"', prompts[0])

    def test_top_level_scenes_accepted(self):
        r = self.reply(); top = r["reusable_brief"].pop("scenes"); r["scenes"] = top
        brain = Brain(r); res = self.run_td(brain)
        self.assertEqual((res["done"], res["errors"]), (1, 0)); self.assertEqual(len(self.out()["reusable_brief"]["scenes"]), 6)
        self.assertEqual(sum(1 for c in brain.calls if c[2] == "teardown_brief"), 1)

    def test_retries_once_then_succeeds(self):
        short = self.reply(); short["reusable_brief"]["scenes"] = short["reusable_brief"]["scenes"][:2]
        replies = [short, json.loads(json.dumps(REPLY))]; prompts = []
        class B3(Brain):
            def ask_json(self, system, prompt, role="write", purpose=None, max_tokens=0, **kw):
                if purpose == "teardown_brief": prompts.append(prompt); self.reply = replies[len(prompts) - 1]
                return super().ask_json(system, prompt, role, purpose, max_tokens, **kw)
        res = self.run_td(B3())
        self.assertEqual((res["done"], res["errors"]), (1, 0)); self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith("reusable_brief.scenes must hold 5-7 scene objects in the given shape.")); self.assertNotIn("Your reply must be complete JSON", prompts[0])
        self.assertNotIn("raw_reply", self.out())

    def test_failure_after_retry_stores_raw_reply(self):
        short = self.reply(); short["reusable_brief"]["scenes"] = []; short["audience"] = "x" * 4000
        brain = Brain(short); res = self.run_td(brain)
        self.assertEqual((res["done"], res["errors"]), (0, 1)); t = self.out()
        self.assertIn("0 usable scenes", t["error"]); self.assertEqual(len(t["raw_reply"]), 3000); self.assertTrue(t["raw_reply"].startswith("{"))
        self.assertEqual(sum(1 for c in brain.calls if c[2] == "teardown_brief"), 2)   # retried exactly once

    def test_copy_check_still_applies(self):
        self.v["hash"] = "h1"; v = dict(self.v)
        words = "stop scrolling right now this one trick saves hours".split()
        brief = T.valid_brief(self.reply()["reusable_brief"]); brief["scenes"][0]["text"] = " ".join(words[:7])
        self.assertTrue(T.copied_phrases(brief, "Stop scrolling right now this one trick saves hours"))


if __name__ == "__main__":
    unittest.main()
