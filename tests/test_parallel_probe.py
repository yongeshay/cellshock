"""Parallel probing, the per-host rate limiter, the per-beat time budget and the static-ffmpeg workflow step. No network.
Run: python -m unittest discover -s tests"""
import json, os, sys, threading, time, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml  # noqa: E402
from engine import beats, retrieval as R  # noqa: E402
from tests.test_retrieval import ColourEmbedder  # noqa: E402


def img(rgb=(200, 30, 30)):
    from PIL import Image
    return Image.new("RGB", (32, 32), rgb)


class Fake:
    """Fake sources: query -> list of candidate dicts; the probe sleeps `delay` and gives a frame that depends on the id."""
    def __init__(self, delay=0.0, sources=None):
        self.delay, self.sources, self.calls, self.lock = delay, sources or {}, [], threading.Lock()
    def search(self, q, n, b): return [dict(c) for c in self.sources.get(q, [])][:n]
    def probe(self, c):
        time.sleep(self.delay)
        with self.lock: self.calls.append(c["id"])
        k = int(c["id"][1:])
        return {"duration": 5.0, "frame": img((40 * (k % 6), 20 * k % 255, 90)), "motion": 0.1 + 0.01 * k}


def cands(prefix, n): return [{"id": f"{prefix}{i}", "source": "x"} for i in range(n)]


class Embedder(ColourEmbedder):
    pass


def run_match(fake, queries=("q",), alts=(), deadline=None, **kw):
    beats_ = [{"beat": 0, "target": "red thing", "query": queries[0], "alts": list(queries[1:]) + list(alts)}]
    return R.match(beats_, fake.search, fake.probe, Embedder(), None, log=lambda m: None, pool=kw.pop("pool", 12), deadline=deadline, **kw)


class ParallelGather(unittest.TestCase):
    def test_same_candidates_in_the_same_order_as_serial(self):
        src = {"q": cands("a", 7), "q2": cands("a", 3)[:2] + cands("b", 8)}
        with mock.patch.object(R, "PROBE_WORKERS", 1): rec1, _ = run_match(Fake(0, src), queries=("q", "q2"))
        rec6, _ = run_match(Fake(0, src), queries=("q", "q2"))
        self.assertEqual(rec1, rec6)
        ids = [c["id"] for c in rec6["0"]["candidates"]]
        self.assertEqual(ids, [f"a{i}" for i in range(7)] + [f"b{i}" for i in range(5)])        # deduplicated, capped at the pool of 12, in search order
        self.assertEqual(R.match.pool["beats"]["0"]["candidates"][0]["id"], "a0")

    def test_probes_run_concurrently(self):
        f = Fake(0.3, {"q": cands("a", 12)}); t = time.monotonic(); rec, _ = run_match(f); wall = time.monotonic() - t
        self.assertEqual(len(f.calls), 12); self.assertLess(wall, 12 * 0.3 * 0.5, wall)         # serial would be 3.6 s; 6 workers about 0.6 s

    def test_a_failing_probe_is_recorded_not_fatal(self):
        f = Fake(0, {"q": cands("a", 4)}); real = f.probe
        def bad(c):
            if c["id"] == "a1": raise RuntimeError("boom")
            return real(c)
        with mock.patch("builtins.print"): rec, _ = R.match([{"beat": 0, "target": "t", "query": "q"}], f.search, bad, Embedder(), None, log=lambda m: None)
        self.assertEqual([c["id"] for c in rec["0"]["candidates"]], ["a0", "a1", "a2", "a3"])


class Limiter(unittest.TestCase):
    def test_never_more_than_four_a_second_per_host_under_eight_threads(self):
        lim = R.RateLimiter(4); stamps = {"a.org": [], "b.org": []}; lock = threading.Lock()
        def work(host):
            for _ in range(6):
                lim.wait(host)
                with lock: stamps[host].append(time.monotonic())
        ts = [threading.Thread(target=work, args=("a.org" if i % 2 else "b.org",)) for i in range(8)]
        t0 = time.monotonic(); [t.start() for t in ts]; [t.join() for t in ts]
        for host, st in stamps.items():
            st.sort(); self.assertEqual(len(st), 24)
            for i in range(len(st) - 4): self.assertGreaterEqual(st[i + 4] - st[i], 0.99, (host, i))   # a fifth read is never inside one second of the first
        self.assertLess(time.monotonic() - t0, 8)
        self.assertGreater(time.monotonic() - t0, 23 / 4 - 0.5)                                       # and it does keep that pace (hosts run side by side)

    def test_ff_waits_per_host_and_strikes_stay_consistent(self):
        calls = []
        class P: returncode = 0; stdout = ""; stderr = "HTTP error 503"
        with mock.patch.object(R, "LIMITER", mock.Mock(wait=lambda h: calls.append(h))), mock.patch("subprocess.run", return_value=P()), mock.patch("time.sleep"):
            R.STRIKES[0] = 0
            r, err = R.ff(["ffprobe", "https://archive.org/x.mp4"], tries=3)
            self.assertEqual(calls, ["archive.org"] * 3); self.assertEqual(R.STRIKES[0], 1)
            R.ff(["ffprobe", "/local.mp4"]); self.assertEqual(calls, ["archive.org"] * 3)           # local files are not rate limited
            R.STRIKES[0] = 0


class Budget(unittest.TestCase):
    def test_spent_budget_means_weak_time_budget_when_nothing_was_scored(self):
        f = Fake(0, {"q": cands("a", 5), "q2": cands("b", 5)}); logs = []
        beats_ = [{"beat": 0, "target": "red thing", "query": "q", "alts": ["q2"]}]
        rec, chosen = R.match(beats_, f.search, f.probe, Embedder(), 0.1, log=logs.append, deadline=time.monotonic() - 1)
        self.assertEqual(f.calls, []); self.assertEqual(rec["0"]["weak_reason"], "time budget"); self.assertEqual(chosen, {}); self.assertTrue(any("time budget" in m for m in logs))
        self.assertIn("time budget", R.qa_check(rec)["detail"])

    def test_budget_runs_out_mid_gather_and_the_scored_ones_are_still_used(self):
        f = Fake(0, {"q": cands("a", 6), "q2": cands("b", 6)})   # the budget is spent after 4 probes (counter-based clock, one worker)
        n = {"k": 0}
        def clock(): return 0.0 if n["k"] < 4 else 1000.0
        def probe2(c):
            n["k"] += 1; return f.probe(c)
        accepted = []
        def accept(b, c): accepted.append(c["id"]); return True
        beats_ = [{"beat": 0, "target": "red thing", "query": "q", "alts": ["q2"]}]
        with mock.patch.object(R, "PROBE_WORKERS", 1), mock.patch.object(R.time, "monotonic", clock):
            rec, chosen = R.match(beats_, f.search, probe2, Embedder(), None, log=lambda m: None, accept=accept, deadline=500.0)
        got = [c["id"] for c in rec["0"]["candidates"]]
        self.assertEqual(got, ["a0", "a1", "a2", "a3"]); self.assertNotIn("b0", f.calls)       # no synonym query was searched
        self.assertEqual(len(accepted), 1); self.assertEqual(chosen[0]["id"], accepted[0]); self.assertIsNone(rec["0"].get("weak_reason")); self.assertEqual(rec["0"]["chosen"], accepted[0])

    def test_no_synonym_retry_after_the_budget(self):
        f = Fake(0, {"q": cands("a", 3)}); n = {"k": 0}
        def clock(): return 0.0 if n["k"] < 3 else 1000.0
        def probe(c): n["k"] += 1; return f.probe(c)
        with mock.patch.object(R.time, "monotonic", clock), mock.patch.object(R, "expand_query", return_value="wider") as eq:
            rec, _ = R.match([{"beat": 0, "target": "t", "query": "q"}], f.search, probe, Embedder(), 2.0, log=lambda m: None, deadline=500.0)   # threshold nobody reaches
        self.assertIsNone(rec["0"]["retry_query"] if "retry_query" in rec["0"] else None); self.assertEqual(rec["0"]["weak_reason"], "time budget")

    def test_beats_budget_defaults_and_env(self):
        self.assertEqual((beats.BUDGET, beats.REDO_BUDGET), (420, 240))
        with mock.patch.dict(os.environ, {"BEAT_BUDGET": "90"}): self.assertEqual(beats.beat_budget(), 90.0)
        with mock.patch.dict(os.environ, {"BEAT_BUDGET": ""}): self.assertEqual(beats.beat_budget(), 420.0)
        with mock.patch.dict(os.environ, {"BEAT_BUDGET": "x"}): self.assertEqual(beats.beat_budget(), 420.0)

    def test_run_beat_passes_a_deadline_and_merge_redo_uses_240(self):
        seen = {}
        class FP:
            is_footage = True
            def find(self, scenes, durs, folder, **kw): seen.update(kw); return []
        t = time.monotonic(); beats.run_beat(FP(), [{"text": "x"}], 0, os.path.join(os.environ.get("TMPDIR", "/tmp"), "rb-test"), 2.0, budget=60, start=t)
        self.assertAlmostEqual(seen["deadline"], t + 60, places=3)
        beats.run_beat(FP(), [{"text": "x"}], 0, os.path.join(os.environ.get("TMPDIR", "/tmp"), "rb-test"), 2.0); self.assertIsNone(seen["deadline"])
        with open(os.path.join(ROOT, "engine", "beats.py")) as fh: src = fh.read()
        self.assertIn("budget=REDO_BUDGET", src)



class StaticFfmpeg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, ".github", "workflows", "stage.yml")) as fh: cls.raw = fh.read()
        cls.jobs = yaml.safe_load(cls.raw)["jobs"]

    def test_yaml_parses_and_no_apt_on_the_main_path(self):
        for j in ("beat", "stage"):
            steps = self.jobs[j]["steps"]; i = next(k for k, s in enumerate(steps) if s.get("name") == "Install ffmpeg")
            self.assertEqual(steps[i - 1]["uses"], "actions/cache@v4"); self.assertEqual(steps[i - 1]["with"]["path"], ".ffmpeg"); self.assertEqual(steps[i - 1]["with"]["key"], "ffmpeg-static-linux64-gpl-v1")
            run = steps[i]["run"]; self.assertIn("BtbN/FFmpeg-Builds", run); self.assertIn("GITHUB_PATH", run); self.assertIn("libx264", run)
            self.assertIn("ffprobe", run); self.assertIn("timeout 180 sudo apt-get", run)
            before_fallback = run[:run.index("else timeout 180")]; self.assertNotIn("apt-get install", before_fallback); self.assertNotIn("sudo", before_fallback)           # apt only in the fallback
        for j in ("plan",): self.assertNotIn("apt-get", json.dumps(self.jobs[j]["steps"]))
        self.assertNotIn("run: sudo apt-get", self.raw)


if __name__ == "__main__": unittest.main()
