"""One full autonomous loop.  python -m engine.autoloop.loop [--niches-count 3] [--per-platform 5] [--top 25] [--reels 12] [--autonomous] [--dispatch] [--save]

Phases, in order (each writes a line {"t","phase","ok","detail"} to data/autoloop/loop_log.jsonl; a failing phase is logged and the loop goes on where it can):
  niches    engine.autoloop.niches.niches()            -> niches.json
  ingest    engine.autoloop.ingest.Ingest              -> videos/, coverage.json   (the top --niches-count niches)
  teardown  engine.autoloop.teardown.run()             -> teardowns/
  briefs    engine.autoloop.briefs.run(top=...)        -> briefs.json + one derived autonomous run per brief
  per reel, for the first --reels runs in briefs order:
    autoscript  pipeline.do_autoscript in this process (research skipped -> ideas -> script -> approval by=autonomous), stops before render
    dispatch    gh workflow run stage.yml --ref <branch> -f stage=render -f run_id=<id> -f params={}   (a render fans out per beat in stage.yml)
Human gate: WITHOUT --autonomous nothing is scripted or dispatched (and briefs.run is a dry run, so no autonomous runs are created). --dispatch needs --autonomous.
Ledger (data/autoloop/ledger.json): before a reel is scripted and again before it is dispatched, ledger.can_reel() (25 cap) and ledger.can_spend(RESERVE_PER_REEL) must hold; a dispatch
reserves RESERVE_PER_REEL ($0.08, the render's own MODEL_BUDGET_USD, see engine/usage.py) as spend and counts the reel. The first failure of either stops the reels for good.
--save commits and pushes (bash .github/save.sh) after every phase and BEFORE each dispatch (the render job checks the ref out: the run has to be on the branch).
Usage of this process's own model calls (niches, teardown) is appended to data/autoloop/usage.jsonl; a run's calls go to its own usage.jsonl. Nothing here ever raises on a platform failure."""
import argparse, glob, json, os, subprocess, sys, time

from engine import usage
from engine.autoloop import budget as B

ROOT = B.ROOT
RESERVE_PER_REEL = 0.08
DATA = "data/autoloop"
PLATFORMS = ("youtube", "tiktok", "instagram")


def now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load(path, default=None):
    try: return json.load(open(path))
    except (OSError, ValueError): return default


def current_branch(root=None):
    b = os.environ.get("GITHUB_REF_NAME")
    if b: return b
    r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, cwd=root or ROOT)
    return r.stdout.strip() or "main"


def dispatch_cmd(run_id, branch):
    return ["gh", "workflow", "run", "stage.yml", "--ref", branch, "-f", "stage=render", "-f", f"run_id={run_id}", "-f", "params={}"]


# ---------- the real phases (imported lazily: each is replaceable through Loop(phases=...))
def _niches(a, root):
    from engine.autoloop import niches
    doc = niches.niches(n=max(5, a.niches_count)); return {"niches": [r.get("slug") for r in doc.get("niches", [])], "source": doc.get("source")}


def _ingest(a, root):
    from engine.autoloop import ingest
    ing = ingest.Ingest(); names = top_niches(root, a.niches_count)
    chosen = ing.chosen_niches(names or None)[:a.niches_count]
    queue = ing.build_queue(chosen, max(1, a.per_platform), ingest.PLATFORMS)
    return {"niches": [r.get("slug") for r in chosen], "coverage": ing.run(queue, ingest.PLATFORMS)}


def _teardown(a, root):
    from engine.autoloop import teardown
    return teardown.run()


def _briefs(a, root):
    from engine.autoloop import briefs
    return briefs.run(top=a.top, root=root, niches=top_niches(root, a.niches_count) or None, dry=not a.autonomous)


def _autoscript(run_id, budget):
    from engine import pipeline
    run = pipeline.Run(run_id); pipeline.do_autoscript(run, {"model_budget_usd": budget}); return {"stages": {k: v.get("status") for k, v in pipeline.Run(run_id).d["stages"].items()}}


def _dispatch(run_id, branch, root):
    r = subprocess.run(dispatch_cmd(run_id, branch), capture_output=True, text=True, cwd=root)
    if r.returncode: raise RuntimeError(f"gh workflow run failed: {(r.stderr or r.stdout).strip()[:300]}")
    return {"cmd": " ".join(dispatch_cmd(run_id, branch))}


def _save(label, root):
    r = subprocess.run(["bash", ".github/save.sh", label], capture_output=True, text=True, cwd=root)
    if r.returncode: raise RuntimeError(f"save failed: {(r.stderr or r.stdout).strip()[:300]}")
    return {"label": label}


def top_niches(root, n):
    doc = _load(os.path.join(root, DATA, "niches.json"), {}) or {}
    return [r.get("slug") for r in doc.get("niches") or [] if isinstance(r, dict) and r.get("slug")][:n]


PHASES = {"niches": _niches, "ingest": _ingest, "teardown": _teardown, "briefs": _briefs, "autoscript": _autoscript, "dispatch": _dispatch, "save": _save}


class Loop:
    def __init__(self, args, root=None, ledger=None, phases=None):
        self.a = args; self.root = root or ROOT; self.phases = {**PHASES, **(phases or {})}
        self.ledger = ledger or B.Ledger(os.path.join(self.root, DATA, "ledger.json"))
        self.log_path = os.path.join(self.root, DATA, "loop_log.jsonl"); self.usage_path = os.path.join(self.root, DATA, "usage.jsonl")
        self.reels, self.dispatched, self.scripted = [], [], []

    # ---------- bookkeeping
    def log(self, phase, ok, detail=None):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        d = detail if isinstance(detail, str) else json.dumps(detail, default=str)[:2000] if detail is not None else ""
        with open(self.log_path, "a") as fh: fh.write(json.dumps({"t": now(), "phase": phase, "ok": bool(ok), "detail": d}) + "\n")
        print(f"[loop] {phase}: {'ok' if ok else 'FAILED'} {d[:200]}", flush=True)

    def flush_usage(self): usage.append_jsonl(self.usage_path, usage.drain())

    def phase(self, name, fn, *args):
        """Runs one phase; never raises (SystemExit from a model budget or a missing key included). Returns (ok, result)."""
        try: res = fn(*args)
        except KeyboardInterrupt: raise
        except BaseException as e:
            self.log(name, False, f"{type(e).__name__}: {str(e)[:300]}"); self.flush_usage(); return False, e
        d = _brief(res)
        if name in ("niches", "ingest") and isinstance(d, dict):   # estimated Apify spend of the run so far
            ap = self.ledger.status()["apify"]; d = {**d, "apify_usd": ap["usd"], "apify_results": ap["results"], "apify_calls": ap["calls"]}
        self.log(name, True, d); self.flush_usage(); return True, res

    def save(self, label):
        if not self.a.save: return True
        ok, _ = self.phase("save", self.phases["save"], f"autoloop {label}", self.root); return ok

    # ---------- the loop
    def run(self):
        a = self.a
        self.ledger.reset_apify()   # the Apify cap (APIFY_MAX_USD, default $1.00) is per loop run
        self.log("start", True, {"niches_count": a.niches_count, "per_platform": a.per_platform, "top": a.top, "reels": a.reels, "autonomous": a.autonomous, "dispatch": a.dispatch,
                                 "ledger": self.ledger.status()})
        for name in ("niches", "ingest", "teardown"):
            self.phase(name, self.phases[name], a, self.root)
            self.save(name)
        ok, rows = self.phase("briefs", self.phases["briefs"], a, self.root); self.save("briefs")
        rows = [r for r in (rows if ok and isinstance(rows, list) else []) if isinstance(r, dict) and r.get("run_id")]
        if not a.autonomous:
            self.log("autoscript", False, "refused: human gate (run with --autonomous to script and dispatch)")
            if a.dispatch: self.log("dispatch", False, "refused: human gate (--dispatch needs --autonomous)")
        else: self.reel_loop(rows)
        self.log("done", True, {"briefs": len(rows), "scripted": self.scripted, "dispatched": self.dispatched, "ledger": self.ledger.status()}); self.save("done")
        return {"briefs": rows, "scripted": self.scripted, "dispatched": self.dispatched}

    def reel_loop(self, rows):
        a = self.a; branch = current_branch(self.root) if a.dispatch else None
        for row in rows[:max(0, a.reels)]:
            rid = row["run_id"]
            why = self.stop_reason()
            if why: self.log("reels", False, f"stopped before {rid}: {why}"); break
            before = _run_cost(rid)
            ok, res = self.phase("autoscript", self.phases["autoscript"], rid, RESERVE_PER_REEL)
            self.ledger.note_spend(max(0.0, _run_cost(rid) - before))
            if not ok:
                if "model budget reached" in str(res): self.log("reels", False, "stopped: model budget reached"); break
                continue
            self.scripted.append(rid); self.save(f"autoscript {rid}")
            if not a.dispatch: continue
            why = self.stop_reason()
            if why: self.log("reels", False, f"stopped before dispatching {rid}: {why}"); break
            if not self.save(f"before dispatch {rid}"): self.log("dispatch", False, f"{rid}: not saved, not dispatched"); continue
            ok, _ = self.phase("dispatch", self.phases["dispatch"], rid, branch, self.root)
            if ok:
                self.ledger.note_reel(); self.ledger.note_spend(RESERVE_PER_REEL); self.dispatched.append(rid)

    def stop_reason(self):
        if not self.ledger.can_reel(): return f"reel cap reached ({self.ledger.caps['reels']})"
        if not self.ledger.can_spend(RESERVE_PER_REEL):
            return f"remaining budget ${self.ledger.status()['spend_left_usd']:.4f} is below the ${RESERVE_PER_REEL:.2f} per-reel reserve"
        return None


def _brief(res):
    if isinstance(res, list): return {"count": len(res)}
    if isinstance(res, dict): return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else (f"{len(v)} items" if hasattr(v, "__len__") else str(v))) for k, v in list(res.items())[:8]}
    return res


def _run_cost(rid):
    from engine import pipeline
    d = _load(os.path.join(pipeline.RUNS, rid, "run.json"), {}) or {}
    return float((d.get("cost") or {}).get("est_usd") or 0)


# ---------- report (the pipeline stage autoloop_report)
def briefs_rows(root):
    d = _load(os.path.join(root, DATA, "briefs.json"), [])
    rows = d.get("briefs") if isinstance(d, dict) else d
    return [r for r in rows or [] if isinstance(r, dict)]


def run_report(rid, runs_dir):
    d = _load(os.path.join(runs_dir, rid, "run.json"))
    if not isinstance(d, dict): return {"run_id": rid, "missing": True}
    calls = usage.read_jsonl(os.path.join(runs_dir, rid, "usage.jsonl"))
    cost = usage.summarize(calls) if calls else (d.get("cost") or usage.summarize([]))
    r = (d.get("stages") or {}).get("render", {}).get("output") or {}; f = r.get("file") if (d.get("stages") or {}).get("render", {}).get("status") == "done" else None
    repo = os.environ.get("GITHUB_REPOSITORY")
    return {"run_id": rid, "stages": {k: v.get("status") for k, v in (d.get("stages") or {}).items()}, "video": f,
            "asset_url": (f"https://github.com/{repo}/releases/download/{rid}/{f}" if repo else f"release:{rid}/{f}") if f else None,
            "qa": ((d.get("stages") or {}).get("qa", {}).get("output") or {}).get("verdict"), "cost": d.get("cost") or cost, "providers": cost.get("providers", []), "_calls": calls}


def report(root=None, runs_dir=None):
    """Collects the loop's files and every run in briefs.json into data/autoloop/report.json (and returns it)."""
    from engine import pipeline
    root = root or ROOT; runs_dir = runs_dir or pipeline.RUNS; data = os.path.join(root, DATA)
    briefs = briefs_rows(root); loop_calls = usage.read_jsonl(os.path.join(data, "usage.jsonl"))
    log_lines = []
    try:
        for line in open(os.path.join(data, "loop_log.jsonl")):
            try: log_lines.append(json.loads(line))
            except ValueError: pass
    except OSError: pass
    td = {p: 0 for p in PLATFORMS}
    for pth in glob.glob(os.path.join(data, "teardowns", "*.json")):
        t = _load(pth, {}) or {}
        if isinstance(t, dict) and not t.get("error"): td[t.get("platform") or "unknown"] = td.get(t.get("platform") or "unknown", 0) + 1
    runs, all_calls = [], list(loop_calls)
    for b in briefs:
        if not b.get("run_id"): continue
        rr = run_report(b["run_id"], runs_dir); all_calls += rr.pop("_calls", []); rr.update({"rank": b.get("rank"), "niche": b.get("niche"), "score": b.get("score")}); runs.append(rr)
    s = usage.summarize(all_calls)
    totals = {"calls": s["calls"], "input_tokens": s["input_tokens"], "output_tokens": s["output_tokens"], "est_usd": s["est_usd"],
              "loop_est_usd": usage.summarize(loop_calls)["est_usd"], "reels_generated": sum(1 for r in runs if r.get("video")), "briefs": len(briefs),
              "teardowns_by_platform": td, "teardowns": sum(td.values())}
    out = {"generated_at": now(), "totals": totals, "runs": runs, "loop_usage": usage.summarize(loop_calls),
           "files": {n: _load(os.path.join(data, n)) for n in ("niches.json", "coverage.json", "briefs.json", "ledger.json")}, "loop_log": log_lines}
    pipeline.write_json(os.path.join(data, "report.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="One full autonomous loop: niches -> ingest -> teardown -> briefs -> autoscript -> dispatch render")
    ap.add_argument("--niches-count", type=int, default=3); ap.add_argument("--per-platform", type=int, default=5); ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--reels", type=int, default=12); ap.add_argument("--autonomous", action="store_true", help="no human gate: script and (with --dispatch) render")
    ap.add_argument("--dispatch", action="store_true", help="dispatch the render workflow for each scripted run (needs gh and GH_TOKEN)")
    ap.add_argument("--save", action="store_true", help="commit and push after every phase (.github/save.sh); on in the workflow")
    a = ap.parse_args(argv); Loop(a).run(); return 0


if __name__ == "__main__":
    sys.exit(main())
