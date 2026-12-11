"""Claude as the only brain (text and vision), through the Anthropic Messages API (plain HTTPS, no SDK needed).

Every call declares a role, and the role picks the model (code defaults below; override per role in the brain config with `models: {role: id}` or `<key>_model`):
  classify  Haiku   presence checks and yes/no / scoring calls: watermark, subject, the blind cut-clip description, the judge, the system ping
  write     Sonnet  scripts, hooks, upload package, rewrites           ("writer" is accepted as an alias)
  research  Sonnet  picking and reading news, extracting facts
  factcheck Sonnet  Vera's checks of a script against its sources
Never Opus by default. Every call is recorded in engine/usage.py (tokens, web searches, estimated dollars)."""
import base64, json, os, re, threading, time, urllib.request, urllib.error
from engine.providers import Provider, provider
from engine import usage

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
MODELS = [SONNET, HAIKU]
ROLES = {"write": ("writer_model", SONNET), "research": ("research_model", SONNET), "factcheck": ("factcheck_model", SONNET), "classify": ("classify_model", HAIKU)}
ALIASES = {"writer": "write"}
API = "https://api.anthropic.com/v1/messages"
WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
ATTEMPTS = 4
BACKOFF = (20, 40, 60)   # seconds to wait after the 1st, 2nd, 3rd failed attempt (429 / 500 / 502 / 503 / 529)
RETRY_CODES = (429, 500, 502, 503, 529)
MAX_CONTINUE = 3         # a search turn the API paused ("pause_turn") is continued at most this many times


def model_for(cfg, role):
    """The model id for a role: cfg["models"][role], else cfg["<key>_model"], else the code default."""
    role = ALIASES.get(role, role)
    if role not in ROLES: raise ValueError(f"unknown model role {role!r} (use one of {', '.join(ROLES)})")
    key, default = ROLES[role]
    return ((cfg.get("models") or {}).get(role)) or cfg.get(key) or default


@provider("brain", "claude", "Claude (Anthropic API)", "Text and vision. Haiku for checks, Sonnet for writing. Pay-as-you-go: a few cents per video. Needs ANTHROPIC_API_KEY.",
          {"research_model": {"type": "select", "label": "Research model", "choices": MODELS, "default": SONNET},
           "writer_model": {"type": "select", "label": "Script model", "choices": MODELS, "default": SONNET},
           "factcheck_model": {"type": "select", "label": "Fact-check model", "choices": MODELS, "default": SONNET},
           "classify_model": {"type": "select", "label": "Checks model (watermark, subject, yes/no)", "choices": MODELS, "default": HAIKU},
           "web_search": {"type": "bool", "label": "Search the web for news", "default": True}})
class Claude(Provider):
    can_search = True

    def __init__(self, cfg, ctx):
        super().__init__(cfg, ctx); self._tl = threading.local()

    # ---------- bookkeeping
    @property
    def last_model(self): return getattr(self._tl, "model", None)

    def last_citations(self):
        """[{title, url}] cited by the last web-searching ask() of this thread."""
        return list(getattr(self._tl, "citations", []))

    def model_for(self, role): return model_for(self.cfg, role)

    # ---------- one HTTP call with retries
    def _post(self, body, timeout, role, purpose=None):
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key: raise SystemExit("ANTHROPIC_API_KEY is not set (add it in GitHub → Settings → Secrets → Actions).")
        usage.check_budget(body["model"], self._input_tokens(body), body.get("max_tokens", 0), len([t for t in body.get("tools") or [] if t.get("name") == "web_search"]) * WEB_SEARCH_TOOL["max_uses"])   # MODEL_BUDGET_USD: stop BEFORE the call that would cross it
        for attempt in range(ATTEMPTS):
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=timeout))
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                if e.code in RETRY_CODES and attempt < ATTEMPTS - 1:
                    print(f"Claude API error {e.code}; trying again in {BACKOFF[attempt]} s ({attempt + 2} of {ATTEMPTS})"); time.sleep(BACKOFF[attempt]); continue
                raise SystemExit(f"Claude API error {e.code}: {msg}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < ATTEMPTS - 1: time.sleep(BACKOFF[attempt]); continue
                raise SystemExit(f"Claude API error: {str(e)[:300]}")
            u = r.get("usage") or {}
            usage.record("claude", body["model"], u.get("input_tokens", 0), u.get("output_tokens", 0), (u.get("server_tool_use") or {}).get("web_search_requests", 0),
                         purpose=purpose or usage.current_purpose() or role)
            self._tl.model = body["model"]
            return r

    @staticmethod
    def _input_tokens(body):
        """A conservative prompt size: 1 token per 3 characters of text (images are not counted by their base64 size: a flat 1600 tokens each)."""
        chars, imgs = len(str(body.get("system") or "")), 0
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, str): chars += len(c)
            else:
                for b in c or []:
                    if b.get("type") == "image": imgs += 1
                    else: chars += len(json.dumps(b))
        return chars // 3 + imgs * usage.IMAGE_TOKENS

    @staticmethod
    def _text(r): return "".join(b.get("text", "") for b in r.get("content") or [] if b.get("type") == "text")

    @staticmethod
    def _cites(r, into):
        for b in r.get("content") or []:
            for c in b.get("citations") or []:
                if c.get("url") and all(c["url"] != x["url"] for x in into): into.append({"title": c.get("title") or "", "url": c["url"]})

    # ---------- text
    def ask(self, system, prompt, role="write", search=False, max_tokens=6000, json_mode=False, purpose=None):
        """Returns the model's final text. role picks the model (see the module doc). search=True lets it use Anthropic's web search tool
        (max 5 searches; counted in the usage record); the pages it cited are in last_citations()."""
        body = {"model": self.model_for(role), "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": prompt}]}
        if search and self.cfg.get("web_search", True): body["tools"] = [dict(WEB_SEARCH_TOOL)]
        self._tl.citations = []; text = ""
        for turn in range(MAX_CONTINUE + 1):
            r = self._post(body, 300, role, purpose); text += self._text(r); self._cites(r, self._tl.citations)
            if r.get("stop_reason") != "pause_turn" or turn == MAX_CONTINUE: break
            body["messages"] = body["messages"][:1] + [{"role": "assistant", "content": r["content"]}]   # the search turn was paused: let it go on
        return text

    # ---------- vision
    def look(self, prompt, images, role="classify", purpose=None, max_tokens=1500):
        """Show the model some JPEG images with a question; returns its reply text."""
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in images] + [{"type": "text", "text": prompt}]
        body = {"model": self.model_for(role), "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
        return self._text(self._post(body, 120, role, purpose))

    def ask_json(self, system, prompt, **kw):
        """Ask for JSON and parse the first JSON object/array in the reply."""
        text = self.ask(system + "\nReply with ONLY valid JSON, no prose, no code fences.", prompt, **kw)
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if not m:
            raise SystemExit(f"Brain returned no JSON: {text[:300]}")
        return json.loads(m.group(0))
