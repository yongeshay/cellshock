"""The loop ledger: caps shared by every stage and process of one autonomous loop, persisted in data/autoloop/ledger.json.
  model spend    $2.00 total      (note_spend / note_calls add est_usd; check() raises BudgetExceeded BEFORE a call that would cross the cap)
  video fetches  120 total, 40 per platform   (note_fetch reserves one atomically; listings are metadata only and are NOT fetches)
  generated reels 25
  apify spend    $1.00 per loop run (env APIFY_MAX_USD; can_apify(est) is checked BEFORE every Apify call, note_apify records the spend; the loop resets the counters at its start)
Every read-modify-write happens under an flock on ledger.json.lock and the file is replaced atomically, so two Ledger objects (or two processes) on one file agree."""
import contextlib, json, os, tempfile

try: import fcntl
except ImportError: fcntl = None   # non-POSIX: atomic replace only

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(ROOT, "data", "autoloop", "ledger.json")
CAPS = {"spend_usd": 2.0, "fetches": 120, "fetches_per_platform": 40, "reels": 25}
APIFY_DEFAULT_USD = 1.0
NEXT_CALL_EST = 0.02   # check() assumes the next model call may cost this much unless told otherwise


class BudgetExceeded(RuntimeError): pass


def apify_cap_from_env():
    try: v = float(os.environ.get("APIFY_MAX_USD", ""))
    except ValueError: return APIFY_DEFAULT_USD
    return v if v >= 0 else APIFY_DEFAULT_USD


class Ledger:
    def __init__(self, path=None, caps=None):
        self.path = path or DEFAULT_PATH
        self.caps = {**CAPS, "apify_usd": apify_cap_from_env(), **(caps or {})}

    # ---------- storage
    @contextlib.contextmanager
    def _locked(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path + ".lock", "a") as lk:
            if fcntl: fcntl.flock(lk, fcntl.LOCK_EX)
            try: yield
            finally:
                if fcntl: fcntl.flock(lk, fcntl.LOCK_UN)

    def _read(self):
        try: d = json.load(open(self.path))
        except (OSError, ValueError): d = {}
        d = d if isinstance(d, dict) else {}
        return {"spend_usd": float(d.get("spend_usd") or 0), "fetches": dict(d.get("fetches") or {}), "reels": int(d.get("reels") or 0),
                "apify_usd": float(d.get("apify_usd") or 0), "apify_results": int(d.get("apify_results") or 0), "apify_calls": int(d.get("apify_calls") or 0)}

    def _write(self, d):
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".", suffix=".tmp")
        with os.fdopen(fd, "w") as fh: json.dump(d, fh, indent=1)
        os.replace(tmp, self.path)

    def _state(self):
        with self._locked(): return self._read()

    # ---------- fetches
    def can_fetch(self, platform):
        d = self._state(); f = d["fetches"]
        return sum(f.values()) < self.caps["fetches"] and int(f.get(platform, 0)) < self.caps["fetches_per_platform"]

    def note_fetch(self, platform):
        """Reserves one video fetch for the platform. True if counted, False (nothing counted) if a cap is reached."""
        with self._locked():
            d = self._read(); f = d["fetches"]
            if sum(f.values()) >= self.caps["fetches"] or int(f.get(platform, 0)) >= self.caps["fetches_per_platform"]: return False
            f[platform] = int(f.get(platform, 0)) + 1; self._write(d); return True

    # ---------- reels
    def can_reel(self): return self._state()["reels"] < self.caps["reels"]

    def note_reel(self):
        """Counts one generated reel. True if counted, False if the 25-reel cap is reached."""
        with self._locked():
            d = self._read()
            if d["reels"] >= self.caps["reels"]: return False
            d["reels"] += 1; self._write(d); return True

    # ---------- model spend
    def can_spend(self, next_est=NEXT_CALL_EST):
        return self._state()["spend_usd"] + max(0.0, float(next_est)) <= self.caps["spend_usd"]

    def check(self, cost_so_far=None, next_est=NEXT_CALL_EST):
        """Call before each model call. cost_so_far overrides the ledger total (e.g. a caller's own running total); raises BudgetExceeded when the
        next call (estimated next_est dollars) would cross the cap."""
        spent = self._state()["spend_usd"] if cost_so_far is None else float(cost_so_far)
        if spent + max(0.0, float(next_est)) > self.caps["spend_usd"]:
            raise BudgetExceeded(f"model spend ${spent:.4f} + next call ~${next_est:.3f} would cross the ${self.caps['spend_usd']:.2f} cap")
        return spent

    def note_spend(self, usd):
        with self._locked():
            d = self._read(); d["spend_usd"] = round(d["spend_usd"] + max(0.0, float(usd or 0)), 6); self._write(d); return d["spend_usd"]

    def note_calls(self, calls):
        """Adds the est_usd of engine.usage call records (dicts) made under the loop."""
        return self.note_spend(sum(float(c.get("est_usd") or 0) for c in calls or []))

    def metered(self, fn, next_est=NEXT_CALL_EST):
        """check(), run fn() (a model call that records into engine.usage), then add what engine.usage buffered during it to the ledger. Returns fn's result.
        If the buffer was drained meanwhile the whole remaining buffer is counted instead of a difference."""
        from engine import usage
        self.check(next_est=next_est)
        before = sum(c["est_usd"] for c in usage.peek())
        try: return fn()
        finally:
            after = sum(c["est_usd"] for c in usage.peek())
            self.note_spend(after - before if after >= before else after)

    # ---------- apify spend
    def can_apify(self, est_usd):
        """True when the estimated cost of the next Apify call still fits under the apify_usd cap."""
        return self._state()["apify_usd"] + max(0.0, float(est_usd)) <= self.caps["apify_usd"] + 1e-9

    def apify_left(self): return max(0.0, self.caps["apify_usd"] - self._state()["apify_usd"])

    def note_apify(self, usd, results=0):
        with self._locked():
            d = self._read(); d["apify_usd"] = round(d["apify_usd"] + max(0.0, float(usd or 0)), 6)
            d["apify_results"] += max(0, int(results or 0)); d["apify_calls"] += 1; self._write(d); return d["apify_usd"]

    def reset_apify(self):
        """Start of a loop run: the Apify cap is per run."""
        with self._locked():
            d = self._read(); d["apify_usd"], d["apify_results"], d["apify_calls"] = 0.0, 0, 0; self._write(d)

    def status(self):
        d = self._state(); f = d["fetches"]
        return {"caps": dict(self.caps), "spend_usd": d["spend_usd"], "spend_left_usd": round(self.caps["spend_usd"] - d["spend_usd"], 6),
                "fetches": {"total": sum(f.values()), "by_platform": f, "left": self.caps["fetches"] - sum(f.values())},
                "reels": {"made": d["reels"], "left": self.caps["reels"] - d["reels"]},
                "apify": {"usd": d["apify_usd"], "left_usd": round(self.caps["apify_usd"] - d["apify_usd"], 6), "cap_usd": self.caps["apify_usd"], "results": d["apify_results"], "calls": d["apify_calls"]}}


_default = None
def default():
    global _default
    if _default is None: _default = Ledger()
    return _default
def can_fetch(p): return default().can_fetch(p)
def note_fetch(p): return default().note_fetch(p)
def can_spend(next_est=NEXT_CALL_EST): return default().can_spend(next_est)
def check(cost_so_far=None, next_est=NEXT_CALL_EST): return default().check(cost_so_far, next_est)
def note_reel(): return default().note_reel()
def status(): return default().status()
