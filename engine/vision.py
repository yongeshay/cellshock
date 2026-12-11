"""One entry point for everything that needs a vision model. Claude is the only provider: no failover chain, no quota bookkeeping.

Vision(brain_cfg, primary=None) offers look(prompt, images) (JPEG bytes in, reply text out) and judge(prompt) (text only). Both are classification calls, so they use
the "classify" role (Haiku by default, see engine/providers/brain/claude.py). Claude's own retry (429 / 5xx with backoff) is the only retry; an error that is still there
after it is raised, and the callers keep the clip and QA warns (engine/confirm.py).
`primary` is a brain instance the caller already has: it is used when it is the vision provider. The provider is "claude" unless the brain config names another one in
`vision_provider` (gemini or openai_compat can be switched back on that way; nothing falls back to them by itself).
After a call, `last` (per thread) says which provider answered: {"look": name, "judge": name}."""
import os, threading
from engine import providers, usage

JUDGE_SYSTEM = "You judge whether a described video frame shows a shot. Reply with JSON only."
KEYS = {"gemini": "GEMINI_API_KEY", "openai_compat": "OPENAI_COMPAT_API_KEY", "claude": "ANTHROPIC_API_KEY"}


class VisionUnavailable(SystemExit):
    """No vision model can be asked (no key). Not retried by callers."""


class Vision:
    def __init__(self, brain_cfg=None, primary=None, ctx=None, extra=None):
        """brain_cfg: the studio.yaml brain section. primary: an already built brain instance (used when it is the vision provider). extra: {name: instance} stand-ins (tests)."""
        self.cfg = dict(brain_cfg or {}); self.primary = primary; self.ctx = ctx; self.extra = dict(extra or {}); self._built = None
        self._tl = threading.local()
        self.primary_name = getattr(primary, "name", None) or self.cfg.get("provider")
        self.name = self.cfg.get("vision_provider") or "claude"

    @property
    def last(self):
        """{"look": name, "judge": name} of the calls made by THIS thread (several threads can share one Vision)."""
        if not hasattr(self._tl, "last"): self._tl.last = {"look": None, "judge": None}
        return self._tl.last

    @property
    def last_model(self):
        """{"look": model, "judge": model} that answered (None when the provider does not report one), this thread only."""
        if not hasattr(self._tl, "last_model"): self._tl.last_model = {"look": None, "judge": None}
        return self._tl.last_model

    def names(self): return [self.name]

    def provider(self, name=None):
        name = name or self.name
        if name in self.extra: return self.extra[name]
        if self._primary_ok() and name == self.name: return self.primary
        if self._built is None or self._built[0] != name:
            c = {**self.cfg, "provider": name} if self.cfg.get("provider") == name else {"provider": name}
            if name == "claude":
                for k in ("classify_model", "models"):
                    if self.cfg.get(k): c[k] = self.cfg[k]
            self._built = (name, providers.get("brain", c, self.ctx))
        return self._built[1]

    def _primary_ok(self):
        """The brain the caller passed can be the vision provider: it can look, and it is Claude (or the configured vision provider), or it is an unnamed stand-in."""
        return self.primary is not None and hasattr(self.primary, "look") and getattr(self.primary, "name", None) in (None, self.name)

    def available(self):
        """True when the vision model could be asked now (a stand-in or a given brain with look(), or the provider's API key is set)."""
        if self.name in self.extra: return True
        if self._primary_ok(): return True
        return bool(os.environ.get(KEYS.get(self.name, ""), ""))

    def usable(self): return [self.name] if self.available() else []

    def _call(self, kind, fn):
        if not self.available(): raise VisionUnavailable(f"no vision model is available ({KEYS.get(self.name, self.name)} is not set)")
        p = self.provider(); reply = fn(p)
        self.last[kind] = self.name; self.last_model[kind] = getattr(p, "last_model", None)
        return reply

    # ---------- the two calls
    def look(self, prompt, images, purpose=None):
        """Show JPEG images with a question; returns the reply text. self.last["look"] names the provider that answered."""
        def go(p):
            if purpose is None: return p.look(prompt, images)
            with usage.purpose(purpose): return p.look(prompt, images)
        return self._call("look", go)

    def judge(self, prompt, purpose=None):
        """A text-only judgement (JSON asked for). self.last["judge"] names the provider that answered."""
        def go(p):
            with usage.purpose(purpose or usage.current_purpose() or "judge"): return p.ask(JUDGE_SYSTEM, prompt, role="classify", max_tokens=400, json_mode=True)
        return self._call("judge", go)
