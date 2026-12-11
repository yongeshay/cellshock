"""What every model call cost. Each call to a model is recorded as
  {stage, purpose, provider, model, input_tokens, output_tokens, web_searches, est_usd, t}
in a process-wide, thread-safe buffer. The pipeline's Run drains the buffer whenever it saves: the calls are appended to runs/<run>/usage.jsonl (one JSON object per
line, the run's trace) and run.d["cost"] is recomputed from that whole file, so it adds up across stages and across the separate processes of a workflow.
A beat job (engine/beats.py, its own process) drains the buffer into its beat folder (usage.jsonl); beats.merge puts those calls back into the buffer, so they
land in the run's trace and cost.

Prices are USD per million tokens (est_usd is an estimate from this table, not a bill). Haiku costs more for a prompt above LONG_PROMPT tokens."""
import contextlib, datetime, json, os, threading

LONG_PROMPT = 100_000   # Haiku: the whole call is priced at the "long" rate when the prompt is above this many tokens
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "in_long": 0.50, "out_long": 2.50},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0},
    "claude-opus-5-5": {"in": 4.0, "out": 20.0},
}
WEB_SEARCH_PER_1000 = 10.0
FIELDS = ("calls", "input_tokens", "output_tokens", "web_searches", "est_usd")

_lock = threading.Lock()
_calls = []
_spent = [0.0]   # est_usd of every call RECORDED by this process (never drained, never counting calls merged in with add()): the per-process model budget
_stage = ["unknown"]
_tl = threading.local()


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def price_of(model):
    """The price row of a model id (a dated id like claude-haiku-5-5-20260101 matches its family); None for an unknown model."""
    m = str(model or "")
    if m in PRICES: return PRICES[m]
    for k in sorted(PRICES, key=len, reverse=True):
        if m.startswith(k): return PRICES[k]
    return None


def est_usd(model, input_tokens=0, output_tokens=0, web_searches=0):
    """Estimated dollars for one call: tokens at the model's rate (Haiku's long-prompt rate above LONG_PROMPT input tokens) plus web searches. 0 for an unknown model's tokens."""
    p = price_of(model); usd = 0.0
    if p:
        long = "in_long" in p and int(input_tokens or 0) > LONG_PROMPT
        usd += int(input_tokens or 0) * p["in_long" if long else "in"] / 1e6 + int(output_tokens or 0) * p["out_long" if long else "out"] / 1e6
    return round(usd + int(web_searches or 0) * WEB_SEARCH_PER_1000 / 1000, 6)


# ---------- what the next calls are for
def set_stage(name):
    """The pipeline stage the following calls belong to (process-wide, so worker threads share it)."""
    _stage[0] = name or "unknown"


def stage_name(): return _stage[0]


@contextlib.contextmanager
def purpose(name):
    """with usage.purpose("subject_judge"): ... labels the calls this thread makes inside the block (an explicit purpose= argument wins)."""
    stack = getattr(_tl, "stack", None)
    if stack is None: stack = _tl.stack = []
    stack.append(name)
    try: yield
    finally: stack.pop()


def current_purpose():
    s = getattr(_tl, "stack", None)
    return s[-1] if s else None


# ---------- the buffer
def record(provider, model, input_tokens=0, output_tokens=0, web_searches=0, purpose=None, stage=None):
    """Adds one call to the buffer and returns it."""
    c = {"stage": stage or stage_name(), "purpose": purpose or current_purpose() or "unlabeled", "provider": provider, "model": model,
         "input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0), "web_searches": int(web_searches or 0),
         "est_usd": est_usd(model, input_tokens, output_tokens, web_searches), "t": now()}
    with _lock: _calls.append(c); _spent[0] += c["est_usd"]
    return c


def add(calls):
    """Puts calls recorded elsewhere (a beat job's usage.jsonl) into the buffer."""
    with _lock: _calls.extend(dict(c) for c in calls or [])


def drain():
    """The buffered calls, removed from the buffer."""
    with _lock:
        out = list(_calls); _calls.clear()
    return out


def peek():
    with _lock: return [dict(c) for c in _calls]


# ---------- files and totals
def read_jsonl(path):
    out = []
    try:
        for line in open(path):
            line = line.strip()
            if not line: continue
            try: c = json.loads(line)
            except ValueError: continue
            if isinstance(c, dict): out.append(c)
    except OSError: pass
    return out


def append_jsonl(path, calls):
    if not calls: return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as fh:
        for c in calls: fh.write(json.dumps(c) + "\n")
        fh.flush()


def _add(row, c):
    row["calls"] += 1; row["input_tokens"] += int(c.get("input_tokens") or 0); row["output_tokens"] += int(c.get("output_tokens") or 0)
    row["web_searches"] += int(c.get("web_searches") or 0); row["est_usd"] += float(c.get("est_usd") or 0)


def summarize(calls):
    """{"calls", "input_tokens", "output_tokens", "web_searches", "est_usd", "by_model": {model: {...}}, "by_stage": {stage: {...}}, "providers": [...]}"""
    blank = lambda: dict.fromkeys(FIELDS, 0)
    out = {**blank(), "by_model": {}, "by_stage": {}, "providers": []}
    for c in calls or []:
        _add(out, c)
        _add(out["by_model"].setdefault(str(c.get("model")), blank()), c); _add(out["by_stage"].setdefault(str(c.get("stage")), blank()), c)
        if c.get("provider") and c["provider"] not in out["providers"]: out["providers"].append(c["provider"])
    for row in (out, *out["by_model"].values(), *out["by_stage"].values()): row["est_usd"] = round(row["est_usd"], 6)
    return out


def reset():
    """Tests: empty the buffer, forget the stage and the process spend."""
    drain(); set_stage("unknown")
    with _lock: _spent[0] = 0.0


# ---------- per-process model budget (env MODEL_BUDGET_USD)
BEAT_SHARE = 0.6   # of a run's model_budget_usd, shared by the beat jobs (split over MAX_BEATS); the stage job keeps the rest
MAX_BEATS = 10     # stage.yml beat matrix max-parallel
IMAGE_TOKENS = 1600


def spent(): return _spent[0]


def budget_limit():
    """The cap in dollars from env MODEL_BUDGET_USD, None when unset or empty. A value that is not a number is an error (a typo must not silently remove the cap)."""
    v = (os.environ.get("MODEL_BUDGET_USD") or "").strip()
    if not v: return None
    try: return float(v)
    except ValueError: raise SystemExit(f"MODEL_BUDGET_USD is not a number: {v!r}")


def estimate_call(model, input_tokens, max_tokens, web_searches=0):
    """A conservative cost of one call about to be made: the prompt at its input rate plus the FULL max_tokens at the output rate, plus every web search the call may use."""
    return est_usd(model, input_tokens, max_tokens, web_searches)


def check_budget(model, input_tokens=0, max_tokens=0, web_searches=0):
    """Call before every model call: raises SystemExit("model budget reached: ...") when this process's spend plus the estimate of the next call would exceed MODEL_BUDGET_USD."""
    cap = budget_limit()
    if cap is None: return None
    est = estimate_call(model, input_tokens, max_tokens, web_searches)
    if spent() + est > cap:
        raise SystemExit(f"model budget reached: ${spent():.4f} spent + ~${est:.4f} for the next {model} call would exceed the ${cap:.4f} cap (MODEL_BUDGET_USD)")
    return est


def budget_for(run_id, role, beats=0, runs_dir=None):
    """The MODEL_BUDGET_USD a job of a run gets, from runs/<id>/run.json settings.model_budget_usd (None when the run has none).
    role "beat": each beat job gets BEAT_SHARE of the budget divided by MAX_BEATS. role "stage": the stage job keeps the rest (the whole budget when there are no beat jobs)."""
    try: b = float(((json.load(open(os.path.join(runs_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs"), run_id, "run.json"))).get("settings") or {}).get("model_budget_usd")))
    except (OSError, ValueError, TypeError): return None
    if role == "beat": return round(b * BEAT_SHARE / MAX_BEATS, 6)
    return round(b * (1 - BEAT_SHARE) if int(beats or 0) > 0 else b, 6)


if __name__ == "__main__":   # python -m engine.usage budget --run run-004 --role beat|stage [--beats N]: prints the number, or nothing (workflow: >> $GITHUB_ENV)
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["budget"]); ap.add_argument("--run", default=""); ap.add_argument("--role", choices=["beat", "stage"], default="stage"); ap.add_argument("--beats", type=int, default=0)
    a = ap.parse_args(); v = budget_for(a.run, a.role, a.beats) if a.run else None
    if v is not None: print(f"{v:.6f}")
