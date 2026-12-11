"""Claude is the only text and vision provider: the role -> model mapping of every call site, the usage / cost record (run.d["cost"], usage.jsonl, beat usage merged),
Claude's retry with backoff, web search counting, no quota-skip state in vision, and the Studio reading run.cost. No network (urlopen is patched). Run: python -m unittest discover -s tests"""
import ast, io, json, os, shutil, subprocess, sys, tempfile, unittest, urllib.error
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from engine import beats, confirm as CF, pipeline, providers, usage, vision as V  # noqa: E402
from engine.agents import writers  # noqa: E402
from engine.providers.brain import claude as C  # noqa: E402

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"
BRAND = {"name": "Cell Shock", "tagline": "t", "rules": "", "banned": [], "audience": "x"}


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def reply(text, inp=100, out=50, searches=0, stop="end_turn", content=None):
    u = {"input_tokens": inp, "output_tokens": out}
    if searches: u["server_tool_use"] = {"web_search_requests": searches}
    return json.dumps({"content": content or [{"type": "text", "text": text}], "usage": u, "stop_reason": stop}).encode()


class FakeAPI:
    """Stands in for urlopen: answers each request from `answer(body)` (bytes, or an Exception to raise) and keeps every request body."""
    def __init__(self, answer): self.answer, self.bodies = answer, []
    def __call__(self, req, timeout=None):
        body = json.loads(req.data); self.bodies.append(body); a = self.answer(body)
        if isinstance(a, BaseException): raise a
        return Resp(a)


def http(code, msg="x"): return urllib.error.HTTPError("u", code, msg, {}, io.BytesIO(msg.encode()))


class Base(unittest.TestCase):
    def setUp(self):
        usage.reset(); self.addCleanup(usage.reset)
        e = mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k"}); e.start(); self.addCleanup(e.stop)
        for k in ("BRAIN_NO_RETRY",): os.environ.pop(k, None)
        self.slept = []; s = mock.patch("engine.providers.brain.claude.time.sleep", self.slept.append); s.start(); self.addCleanup(s.stop)

    def api(self, answer):
        a = FakeAPI(answer); p = mock.patch("urllib.request.urlopen", a); p.start(); self.addCleanup(p.stop); return a

    def brain(self, **cfg): return providers.get("brain", {"provider": "claude", **cfg}, None)


class Models(Base):
    def test_defaults_and_overrides(self):
        b = self.brain()
        self.assertEqual({r: b.model_for(r) for r in ("classify", "write", "writer", "research", "factcheck")},
                         {"classify": HAIKU, "write": SONNET, "writer": SONNET, "research": SONNET, "factcheck": SONNET})
        self.assertTrue(all(OPUS not in (b.model_for(r)) for r in C.ROLES)); self.assertNotIn(OPUS, C.MODELS)
        self.assertEqual(self.brain(models={"classify": SONNET}).model_for("classify"), SONNET)
        self.assertEqual(self.brain(writer_model="x").model_for("write"), "x")
        with self.assertRaises(ValueError): b.model_for("bogus")

    def test_studio_yaml_defaults_to_claude(self):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "studio.yaml")))["brain"]
        self.assertEqual(cfg["provider"], "claude"); b = providers.get("brain", cfg, None)
        self.assertEqual((b.model_for("classify"), b.model_for("write"), b.model_for("research"), b.model_for("factcheck")), (HAIKU, SONNET, SONNET, SONNET))

    def test_every_model_call_declares_its_role(self):
        """Source scan: each .ask / .ask_json / .look call on a brain or vision in engine/ names a role (look / judge on Vision are classify by construction)."""
        seen = []
        for dp, _, fs in os.walk(os.path.join(ROOT, "engine")):
            if "providers" in dp.split(os.sep) and "brain" in dp.split(os.sep): continue
            for f in fs:
                if not f.endswith(".py") or f == "vision.py": continue   # Vision.judge is role classify by construction and labels its call with usage.purpose()
                for n in ast.walk(ast.parse(open(os.path.join(dp, f)).read())):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("ask", "ask_json") and isinstance(n.func.value, ast.Name) and n.func.value.id in ("brain", "b", "p"):
                        kw = {k.arg: k.value for k in n.keywords}; seen.append((f, n.lineno))
                        self.assertIn("role", kw, f"{f}:{n.lineno} .{n.func.attr}() has no explicit role"); self.assertIn("purpose", kw, f"{f}:{n.lineno} has no purpose")
                        self.assertIn(kw["role"].value, ("write", "research", "factcheck", "classify"), f"{f}:{n.lineno}")
        self.assertGreaterEqual(len(seen), 12)


class CallSites(Base):
    """Every call site, run through the real Claude provider with a stand-in API: the model that is asked is the one the table says."""
    TABLE = {  # purpose -> (role, model)
        "research_search": ("research", SONNET), "research_pick": ("research", SONNET), "research_facts": ("research", SONNET), "ideas": ("write", SONNET),
        "script": ("write", SONNET), "script_targets": ("write", SONNET), "fact_check": ("factcheck", SONNET), "vera_fix": ("factcheck", SONNET), "package": ("write", SONNET),
        "system_ping": ("classify", HAIKU), "cut_clip_describe": ("classify", HAIKU), "subject_judge": ("classify", HAIKU), "watermark_check": ("classify", HAIKU)}

    def test_writers(self):
        a = self.api(lambda b: reply(json.dumps({"scenes": [], "pass": True, "detail": "ok", "lines": [], "hooks": [{"id": "A", "text": "h"}], "angle": "a", "title": "T", "description": "D", "tags": [],
                                                  "candidates": [{"title": "t", "source": "s", "url": "u", "date": "d", "why": "w", "facts": []}], "picked": 0})))
        b = self.brain(); rs = {"picked": {"title": "T", "facts": ["f"]}}
        writers.research(b, BRAND, None, [], [], search=True); writers.ideas(b, BRAND, rs); writers.script(b, BRAND, rs, {"hooks": [{"id": "A", "text": "h"}]})
        writers.fact_check(b, BRAND, rs, [{"text": "x"}]); writers.vera_fix(b, BRAND, rs, [{"text": "x"}]); writers.package(b, BRAND, rs, [{"text": "x"}])
        try: writers.script_infographic(b, BRAND, rs, {"hooks": [{"id": "A", "text": "h"}]})
        except Exception: pass
        got = {c["purpose"]: c["model"] for c in usage.peek()}
        for p in ("research_search", "ideas", "script", "fact_check", "vera_fix", "package"): self.assertEqual(got[p], self.TABLE[p][1], p)
        self.assertEqual(a.bodies[0]["tools"][0], {"type": "web_search_20250305", "name": "web_search", "max_uses": 5})

    def test_feeds_research_and_snug_script(self):
        from engine import feeds
        item = {"title": "Big news", "summary": "s", "date": "2026-12-01", "url": "http://x/1", "feed": "F"}; text = "word " * 400 + " the exact quote is right here in the article body okay " * 3
        def answer(body):
            m = body["messages"][0]["content"]
            if "Here are recent news items" in m: return reply('{"candidates":[{"index":0,"why":"w"}],"picked":0}')
            if m.startswith("Article:"): return reply(json.dumps({"source": "J", "date": "2026-12-01", "facts": [{"fact": f"f{i}", "quote": "the exact quote is right here in the article body okay"} for i in range(5)], "paper_url": ""}))
            if "does not contain its subject" in m: return reply('{"scenes": []}')
            return reply(json.dumps({"scenes": [{"text": "A line.", "target": "a cat on a mat", "subject": "cat", "shot": {"query": "cat"}}]}))
        self.api(answer)
        with mock.patch.object(feeds, "items", lambda *a, **k: [item]), mock.patch.object(feeds, "article_text", lambda u: text):
            r = writers.research(self.brain(web_search=False), BRAND, None, [], ["f"])
        self.assertEqual(r["picked"]["title"], "Big news")
        writers.script_snug(self.brain(), BRAND, r, {"hooks": [{"id": "A", "text": "h"}], "angle": "a"})
        got = {}
        for c in usage.peek(): got.setdefault(c["purpose"], set()).add(c["model"])
        self.assertEqual(got["research_pick"], {SONNET}); self.assertEqual(got["research_facts"], {SONNET}); self.assertEqual(got["script"], {SONNET})

    def test_checks_use_haiku(self):
        def answer(body):
            m = body["messages"][0]["content"]
            if isinstance(m, list): return reply(json.dumps({"frames": [{"things": ["cat"], "seen": "a cat", "watermark": None}] * 3, "watermark_present": False, "watermark_confidence": 0.0}))
            if body.get("system", "").startswith("You judge"): return reply(json.dumps({"frames": [{"subject_visible": "clearly", "score": 0.9}] * 3}))
            return reply("ready")
        a = self.api(answer); vis = V.Vision({"provider": "claude"}, primary=self.brain())
        res = CF.check_clip(vis, [Image.new("RGB", (64, 64))] * 3, "a cat on a mat", "cat")
        self.assertEqual(res["action"], "ok"); self.assertEqual((res["provider"], res["judge_provider"]), ("claude", "claude"))
        self.brain().ask("s", "p", role="classify", purpose="system_ping")
        got = {c["purpose"]: c["model"] for c in usage.peek()}
        self.assertEqual(got, {"cut_clip_describe": HAIKU, "subject_judge": HAIKU, "system_ping": HAIKU}); self.assertEqual({b["model"] for b in a.bodies}, {HAIKU})
        usage.drain(); V.Vision({}, primary=self.brain()).look("p", [b"x"], purpose="watermark_check"); self.assertEqual(usage.peek()[0]["model"], HAIKU)

    def test_no_call_site_uses_opus(self):
        names = set()
        for dp, _, fs in os.walk(os.path.join(ROOT, "engine")):
            for f in fs:
                if f.endswith(".py") and f != "usage.py": names |= {OPUS} if OPUS in open(os.path.join(dp, f)).read() else set()
        self.assertEqual(names, set())   # the price table (usage.py) is the only place that knows the id


class Retry(Base):
    def test_429_retries_with_backoff_then_answers(self):
        seq = [http(429), http(529), http(500), reply("done")]; a = self.api(lambda b: seq.pop(0))
        self.assertEqual(self.brain().ask("s", "p", role="write"), "done"); self.assertEqual(self.slept, [20, 40, 60]); self.assertEqual(len(a.bodies), 4)
        self.assertEqual(len(usage.peek()), 1)   # only the answered call is a recorded call

    def test_gives_up_after_4_attempts_and_the_error_surfaces(self):
        a = self.api(lambda b: http(429, "slow down"))
        with self.assertRaises(SystemExit) as cm: self.brain().ask("s", "p", role="write")
        self.assertIn("Claude API error 429", str(cm.exception)); self.assertEqual((len(a.bodies), self.slept), (4, [20, 40, 60]))

    def test_other_errors_are_not_retried(self):
        a = self.api(lambda b: http(400, "bad")); 
        with self.assertRaises(SystemExit): self.brain().ask("s", "p", role="write")
        self.assertEqual((len(a.bodies), self.slept), (1, []))

    def test_vision_has_no_quota_state_and_raises_after_the_retries(self):
        for gone in ("EXHAUSTED", "kind_of", "is_quota", "_Time", "_install", "ROUND_WAIT", "ROUNDS", "FastFail"): self.assertFalse(hasattr(V, gone), gone)
        a = self.api(lambda b: http(429, "daily quota exceeded per day")); vis = V.Vision({"provider": "claude"}, primary=self.brain())
        for _ in range(2):
            with self.assertRaises(SystemExit): vis.look("p", [b"x"])
        self.assertEqual(len(a.bodies), 8)               # each look asked again (4 attempts), never skipped for "quota"
        self.assertEqual(vis.usable(), ["claude"]); self.assertTrue(vis.available())

    def test_vision_default_chain_is_claude_only(self):
        for k in ("GEMINI_API_KEY", "OPENAI_COMPAT_API_KEY"): os.environ[k] = "k"
        vis = V.Vision({"provider": "gemini"}); self.assertEqual((vis.names(), vis.usable()), (["claude"], ["claude"]))
        self.assertEqual(V.Vision({"provider": "claude"}, primary=self.brain()).names(), ["claude"])
        self.assertEqual(V.Vision({"provider": "claude", "vision_provider": "gemini"}).names(), ["gemini"])   # switching back is a config choice
        os.environ.pop("ANTHROPIC_API_KEY"); self.assertFalse(V.Vision({"provider": "claude"}).available())
        with self.assertRaises(V.VisionUnavailable): V.Vision({"provider": "claude"}).look("p", [b"x"])


class WebSearch(Base):
    def test_searches_are_counted_and_citations_parsed(self):
        content = [{"type": "server_tool_use", "name": "web_search", "input": {}}, {"type": "web_search_tool_result", "content": []},
                   {"type": "text", "text": '{"a": 1}', "citations": [{"type": "web_search_result_location", "url": "http://a/1", "title": "A"}, {"type": "web_search_result_location", "url": "http://a/1", "title": "A"}]},
                   {"type": "text", "text": " tail", "citations": [{"url": "http://b/2", "title": "B"}]}]
        a = self.api(lambda b: reply("", 1000, 200, searches=3, content=content)); b = self.brain()
        self.assertEqual(b.ask("s", "p", role="research", search=True, purpose="research_search"), '{"a": 1} tail')
        self.assertEqual(b.last_citations(), [{"title": "A", "url": "http://a/1"}, {"title": "B", "url": "http://b/2"}])
        c = usage.peek()[0]; self.assertEqual((c["web_searches"], c["purpose"]), (3, "research_search")); self.assertAlmostEqual(c["est_usd"], 1000 * 2 / 1e6 + 200 * 10 / 1e6 + 3 * 0.01, 6)
        self.assertEqual(a.bodies[0]["tools"], [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}])
        b.ask("s", "p", role="research", search=False); self.assertNotIn("tools", a.bodies[1])
        self.assertEqual(self.brain(web_search=False).ask("s", "p", role="research", search=True) and "tools" in a.bodies[2], False)

    def test_paused_search_turn_is_continued_and_both_calls_counted(self):
        seq = [reply("part one ", 10, 5, searches=1, stop="pause_turn"), reply("part two", 20, 7)]; a = self.api(lambda b: seq.pop(0))
        self.assertEqual(self.brain().ask("s", "p", role="research", search=True), "part one part two")
        self.assertEqual(a.bodies[1]["messages"][1]["role"], "assistant"); s = usage.summarize(usage.peek()); self.assertEqual((s["calls"], s["web_searches"], s["input_tokens"]), (2, 1, 30))

    def test_research_adds_cited_pages_to_sources(self):
        content = [{"type": "text", "text": json.dumps({"candidates": [{"title": "t", "source": "s", "url": "http://u", "date": "d", "why": "w", "facts": []}], "picked": 0}),
                    "citations": [{"url": "http://cited", "title": "C"}]}]
        self.api(lambda b: reply("", content=content)); r = writers.research(self.brain(), BRAND, None, [], [], search=True)
        self.assertEqual([x["url"] for x in r["sources"]], ["http://u", "http://cited"])


class Prices(unittest.TestCase):
    def test_price_table(self):
        e = usage.est_usd
        self.assertAlmostEqual(e(HAIKU, 100_000, 1_000_000), 0.01 + 0.50)         # <= 100,000: cheap tier
        self.assertAlmostEqual(e(HAIKU, 100_001, 10_000), 100_001 * 0.5 / 1e6 + 10_000 * 2.5 / 1e6, places=5)                                                      # above: 0.50 / 2.50
        self.assertAlmostEqual(e(SONNET, 1_000_000, 1_000_000), 12.0); self.assertAlmostEqual(e(OPUS, 1_000_000, 1_000_000), 24.0)
        self.assertAlmostEqual(e(SONNET, 0, 0, 1000), 10.0); self.assertEqual(e("mystery", 5, 5), 0.0); self.assertAlmostEqual(e(HAIKU + "-20261201", 100_000, 0), 0.01)


class RunCost(Base):
    """A simulated render + QA with stand-in Claude responses: run.d["cost"], usage.jsonl, and the beat jobs' calls merged."""
    def setUp(self):
        super().setUp(); self.tmp = tempfile.mkdtemp(); self.old = (pipeline.RUNS, pipeline.WORK); pipeline.RUNS, pipeline.WORK = os.path.join(self.tmp, "runs"), os.path.join(self.tmp, "work")
        self.addCleanup(self.cleanup)

    def cleanup(self):
        pipeline.RUNS, pipeline.WORK = self.old; shutil.rmtree(self.tmp)

    def answer(self, body):
        m = body["messages"][0]["content"]
        if isinstance(m, list): return reply(json.dumps({"frames": [{"things": ["cat"], "seen": "a cat", "watermark": None}] * 3, "watermark_present": False, "watermark_confidence": 0.0}), 2000, 300)
        if body.get("system", "").startswith("You judge"): return reply(json.dumps({"frames": [{"subject_visible": "clearly", "score": 0.9}] * 3}), 400, 40)
        if "fact checker" in body.get("system", "") or "Vera" in body.get("system", ""): return reply('{"pass": true, "detail": "ok"}', 3000, 100)
        return reply('{"title": "T", "description": "D", "tags": ["a"]}', 1500, 200)

    def test_render_and_qa_cost(self):
        self.api(self.answer); run = pipeline.Run("run-980", create=True, topic="t", settings={})
        run.stage("research", "done", {"picked": {"title": "T", "facts": ["A line."]}})
        run.stage("render", "working"); vis = V.Vision(run.cfg["brain"], primary=pipeline.brain(run))
        self.assertEqual(run.cfg["brain"]["provider"], "claude")
        res = CF.check_clip(vis, [Image.new("RGB", (64, 64))] * 3, "a cat on a mat", "cat"); self.assertEqual(res["action"], "ok")
        v = {"name": "v1", "duration": 30.0, "lufs": -14.0}
        pipeline.do_qa(run, v, [{"text": "A line."}])
        c = run.d["cost"]; lines = usage.read_jsonl(os.path.join(run.dir, "usage.jsonl"))
        self.assertEqual(len(lines), 4); self.assertEqual(c["calls"], 4)
        self.assertEqual({x["provider"] for x in lines}, {"claude"}); self.assertEqual(c["providers"], ["claude"])
        self.assertEqual(sorted(x["purpose"] for x in lines), ["cut_clip_describe", "fact_check", "package", "subject_judge"])
        self.assertEqual((c["input_tokens"], c["output_tokens"], c["web_searches"]), (2000 + 400 + 3000 + 1500, 300 + 40 + 100 + 200, 0))
        want = 2400 * 0.10 / 1e6 + 340 * 0.50 / 1e6 + 4500 * 2 / 1e6 + 300 * 10 / 1e6   # Haiku: 2000+400 in, 300+40 out; Sonnet: 3000+1500 in, 100+200 out
        self.assertAlmostEqual(c["est_usd"], want, 6); self.assertAlmostEqual(sum(x["est_usd"] for x in lines), want, 6)
        self.assertEqual(set(c["by_model"]), {HAIKU, SONNET}); self.assertEqual((c["by_model"][HAIKU]["calls"], c["by_model"][SONNET]["calls"]), (2, 2))
        self.assertAlmostEqual(c["by_model"][HAIKU]["est_usd"] + c["by_model"][SONNET]["est_usd"], c["est_usd"], 6)
        self.assertEqual({k: v["calls"] for k, v in c["by_stage"].items()}, {"render": 2, "qa": 1, "package": 1})
        self.assertEqual(json.load(open(run.path))["cost"], c)                                    # saved in run.json for Studio
        for k in ("stage", "purpose", "provider", "model", "input_tokens", "output_tokens", "web_searches", "est_usd", "t"): self.assertIn(k, lines[0])

    def test_cost_accumulates_across_processes(self):
        self.api(self.answer); run = pipeline.Run("run-981", create=True, topic="t", settings={})
        run.stage("script", "working"); pipeline.brain(run).ask("s", "p", role="write", purpose="script"); run.save()
        first = run.d["cost"]["est_usd"]; self.assertEqual(run.d["cost"]["calls"], 1)
        again = pipeline.Run("run-981"); again.stage("qa", "working"); pipeline.brain(again).ask("s", "p", role="write", purpose="package"); again.save()   # a later stage = a new process
        self.assertEqual(again.d["cost"]["calls"], 2); self.assertAlmostEqual(again.d["cost"]["est_usd"], 2 * first, 6)
        self.assertEqual(len(usage.read_jsonl(os.path.join(again.dir, "usage.jsonl"))), 2)

    def test_haiku_long_prompt_tier(self):
        self.api(lambda b: reply("x", 150_000, 1000)); run = pipeline.Run("run-982", create=True, settings={}); pipeline.brain(run).ask("s", "p", role="classify"); run.save()
        self.assertAlmostEqual(run.d["cost"]["est_usd"], 150_000 * 0.5 / 1e6 + 1000 * 2.5 / 1e6, 6)

    def test_web_search_cost_in_the_run(self):
        self.api(lambda b: reply("{}", 1000, 100, searches=4)); run = pipeline.Run("run-983", create=True, settings={}); pipeline.brain(run).ask("s", "p", role="research", search=True); run.save()
        self.assertEqual(run.d["cost"]["web_searches"], 4); self.assertAlmostEqual(run.d["cost"]["est_usd"], 1000 * 2 / 1e6 + 100 * 10 / 1e6 + 0.04, 6)

    def test_beat_usage_is_written_to_the_beat_folder_and_merged_into_the_run(self):
        self.api(self.answer); run = pipeline.Run("run-984", create=True, settings={}); work = run.work
        run.track_usage = False; usage.set_stage("footage")                    # what beats.cmd_run does
        for n in (0, 1):
            vis = V.Vision(run.cfg["brain"], primary=pipeline.brain(run)); CF.check_clip(vis, [Image.new("RGB", (64, 64))] * 3, "a cat", "cat")
            run.save(); usage.append_jsonl(os.path.join(beats.beat_dir(work, n), "usage.jsonl"), usage.drain())
        self.assertFalse(os.path.exists(os.path.join(run.dir, "usage.jsonl"))); self.assertNotIn("cost", run.d)     # nothing leaked into the run from the beat process
        self.assertEqual(len(usage.read_jsonl(os.path.join(beats.beat_dir(work, 1), "usage.jsonl"))), 2)
        # the stage job: its own call, then merge
        stage = pipeline.Run("run-984"); stage.stage("render", "working"); pipeline.brain(stage).ask("s", "p", role="write", purpose="package")
        self.assertEqual(beats.take_usage(work), 4); self.assertEqual(beats.take_usage(work), 0)                      # taken once
        stage.save(); c = stage.d["cost"]
        self.assertEqual((c["calls"], c["by_stage"]["footage"]["calls"], c["by_stage"]["render"]["calls"]), (5, 4, 1)); self.assertEqual(c["providers"], ["claude"])
        self.assertEqual(len(usage.read_jsonl(os.path.join(stage.dir, "usage.jsonl"))), 5)

    def test_beat_command_keeps_its_calls_out_of_the_run(self):
        src = open(os.path.join(ROOT, "engine", "beats.py")).read()
        self.assertIn("run.track_usage = False", src); self.assertIn('"usage.jsonl"', src)


class Studio(unittest.TestCase):
    def test_index_html_reads_run_cost(self):
        html = open(os.path.join(ROOT, "web", "index.html")).read()
        for needle in ("run.cost", "Model cost:", "by_model", "est_usd", "costBox(run)"): self.assertIn(needle, html)
        self.assertFalse(os.path.exists(os.path.join(ROOT, "web", "api", "cost.js")))

    def test_cost_box_renders_total_and_breakdown(self):
        if not shutil.which("node"): self.skipTest("node is not installed")
        html = open(os.path.join(ROOT, "web", "index.html")).read()
        a, b = html.index("const usd = n =>"), html.index("const st = (run, id) =>")
        js = "const esc = s => String(s ?? '').replace(/[&<>\"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));\n" + html[a:b] + \
             "\nconst run = {cost: {calls: 37, est_usd: 0.042, by_model: {'claude-haiku-5-5': {calls: 30, input_tokens: 9000, output_tokens: 900, web_searches: 0, est_usd: 0.002}, 'claude-sonnet-5-5': {calls: 7, input_tokens: 14000, output_tokens: 2000, web_searches: 1, est_usd: 0.04}}}};\n" + \
             "console.log(JSON.stringify(costBox(run))); console.log(JSON.stringify(costBox({}))); console.log(JSON.stringify(costBox({cost: {calls: 0}})));"
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout.split("\n"); out[0] = json.loads(out[0])
        self.assertIn("Model cost: $0.042 · 37 calls", out[0]); self.assertIn("claude-haiku-5-5", out[0]); self.assertIn("$0.040", out[0]); self.assertIn("1 searches", out[0]); self.assertEqual(out[1:3], ['""', '""'])


if __name__ == "__main__":
    unittest.main()
