"""Any open model behind an OpenAI-compatible API: OpenRouter's free models, Groq's free tier, or your own server (Ollama, vLLM).
Needs OPENAI_COMPAT_API_KEY (and the base URL below)."""
import json, os, re, sys, time, urllib.request, urllib.error
from engine.providers import Provider, provider

DEFAULT_VISION_MODEL = "meta/muse-ember-1.1:free"
MAX_MODEL_TRIES = 4
_DEAD = set()        # model slugs an endpoint said are unavailable; skipped for the rest of this process
_LISTINGS = {}       # base_url -> the parsed /models "data" list (fetched once per process)
_GONE = re.compile(r"unavailable|not found|no endpoints|not free|no longer|does not exist|not a valid model|deprecated", re.I)


def _models_listing(base_url, key):
    base = base_url.rstrip("/")
    if base not in _LISTINGS:
        req = urllib.request.Request(base + "/models", headers={"authorization": f"Bearer {key}"})
        _LISTINGS[base] = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return _LISTINGS[base]


def free_models(base_url, key, need_image):
    """Free OpenRouter models that take image (need_image) or text input and give text, largest context first. [] on any error or for other services."""
    try:
        if "openrouter.ai" not in (base_url or ""): return []
        out = []
        for m in _models_listing(base_url, key):
            a = m.get("architecture") or {}
            if not str(m.get("id", "")).endswith(":free"): continue
            if ("image" if need_image else "text") not in (a.get("input_modalities") or []): continue
            if "text" not in (a.get("output_modalities") or []): continue
            out.append((-(m.get("context_length") or 0), m["id"]))
        return [i for _, i in sorted(out)]
    except Exception:
        return []


def first_json_object(text):
    """The first balanced {...} in text (also inside ```json fences or after prose) that json.loads reads as an object; raises ValueError with a readable message when there is none."""
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    i = t.find("{")
    while i != -1:
        depth, instr, esc = 0, False, False
        for j in range(i, len(t)):
            c = t[j]
            if instr:
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == '"': instr = False
            elif c == '"': instr = True
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        d = json.loads(t[i:j + 1])
                        if isinstance(d, dict): return d
                    except ValueError: pass
                    break
        i = t.find("{", i + 1)
    raise ValueError("reply had no JSON object: " + " ".join(t.split())[:120])


def _parts_text(c):
    if isinstance(c, str): return c
    if isinstance(c, list):
        out = []
        for x in c:
            if isinstance(x, str): out.append(x)
            elif isinstance(x, dict) and isinstance(x.get("text"), str): out.append(x["text"])
        return "".join(out)
    return ""


def reply_text(data):
    """The reply text of a chat/completions answer: message.content (string or list of parts), else message.reasoning / reasoning_content. "" when there is none."""
    m = data["choices"][0]["message"]
    text = _parts_text(m.get("content"))
    if not text.strip():
        text = _parts_text(m.get("reasoning")) or _parts_text(m.get("reasoning_content"))
    return text


def _no_json(model, text):
    print("OpenRouter %s: reply had no JSON: %s" % (model, " ".join((text or "").split())[:200]), file=sys.stderr)


def _model_gone(code, msg):
    return code == 404 or (code in (400, 403) and bool(_GONE.search(msg)))


@provider("brain", "openai_compat", "Open model (OpenRouter / Groq / own server)", "Open-source models such as Llama, Qwen or DeepSeek. Many are free on OpenRouter or Groq. Needs OPENAI_COMPAT_API_KEY.",
          {"base_url": {"type": "select", "label": "Service", "choices": ["https://openrouter.ai/api/v1", "https://api.groq.com/openai/v1", "http://localhost:11434/v1"], "default": "https://openrouter.ai/api/v1", "custom": True},
           "research_model": {"type": "text", "label": "Research model", "default": "meta-llama/llama-3.3-70b-instruct:free"},
           "writer_model": {"type": "text", "label": "Script model", "default": "meta-llama/llama-3.3-70b-instruct:free"}})
class OpenAICompat(Provider):
    can_search = False
    last_model = None   # the model that actually answered the latest call

    def _candidates(self, model, need_image, key):
        """The configured model first (when alive), then discovered free models, none dead, at most MAX_MODEL_TRIES. Discovery happens only when asked for the next one."""
        tried = 0
        if model not in _DEAD: tried += 1; yield model
        for m in free_models(self.cfg["base_url"], key, need_image):
            if tried >= MAX_MODEL_TRIES: return
            if m in _DEAD or m == model: continue
            tried += 1; yield m

    def ask(self, system, prompt, role="writer", search=False, max_tokens=8000, json_mode=False, retries=None, purpose=None):
        """retries: how many times a 429/5xx answer is asked again after a wait (default 4; 0 = a single attempt, as does env BRAIN_NO_RETRY)."""
        role = {"write": "writer", "factcheck": "research", "classify": "research"}.get(role, role)   # Claude's role names
        retries = 0 if os.environ.get("BRAIN_NO_RETRY") else (4 if retries is None else retries)
        key = os.environ.get("OPENAI_COMPAT_API_KEY", "none")
        body = {"model": self.cfg[f"{role}_model"], "max_tokens": max_tokens, "temperature": 0.7,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if json_mode: body["response_format"] = {"type": "json_object"}
        last_err = None; nojson = []
        for model in self._candidates(self.cfg[f"{role}_model"], False, key):
            body["model"] = model; attempt = 0
            while True:
                req = urllib.request.Request(self.cfg["base_url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"authorization": f"Bearer {key}", "content-type": "application/json"})
                try:
                    text = reply_text(json.load(urllib.request.urlopen(req, timeout=300)))
                    if json_mode or not text.strip():
                        try: first_json_object(text)
                        except ValueError: _no_json(model, text); nojson.append(model); break
                    self.last_model = model; return text
                except (KeyError, IndexError, TypeError, AttributeError): _no_json(model, ""); nojson.append(model); break
                except urllib.error.HTTPError as e:
                    msg = e.read().decode()[:400]
                    if _model_gone(e.code, msg): _DEAD.add(model); last_err = f"Model API error {e.code}: {msg}"; break
                    if e.code == 400 and body.get("response_format"): body.pop("response_format", None); continue
                    if e.code in (429, 500, 502, 503) and attempt < retries: attempt += 1; time.sleep(30 * attempt); continue
                    raise SystemExit(f"Model API error {e.code}: {msg}")
        if nojson: raise SystemExit("no OpenRouter model returned JSON (%s)" % ", ".join(nojson))
        raise SystemExit(last_err or "Model API error: no model available")

    def look(self, prompt, images, role="research", purpose=None):
        """Show the model some JPEG images with a question (OpenAI image_url data URIs); returns its reply text. Vision model: cfg `vision_model`."""
        role = {"write": "writer", "factcheck": "research", "classify": "research"}.get(role, role)
        import base64
        key = os.environ.get("OPENAI_COMPAT_API_KEY", "none"); model0 = self.cfg.get("vision_model") or DEFAULT_VISION_MODEL
        content = [{"type": "text", "text": prompt}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}} for b in images]
        body = {"max_tokens": 4000, "temperature": 0, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": content}]}
        last_err = None; nojson = []
        for model in self._candidates(model0, True, key):
            body["model"] = model; attempt = 0
            while True:   # a rate limit is handed to the caller quickly (engine/vision.py fails over to the next provider)
                req = urllib.request.Request(self.cfg["base_url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"authorization": f"Bearer {key}", "content-type": "application/json"})
                try:
                    text = reply_text(json.load(urllib.request.urlopen(req, timeout=120)))
                    try: first_json_object(text)
                    except ValueError: _no_json(model, text); nojson.append(model); break
                    self.last_model = model; return text
                except (KeyError, IndexError, TypeError, AttributeError): _no_json(model, ""); nojson.append(model); break
                except urllib.error.HTTPError as e:
                    msg = e.read().decode()[:300]
                    if _model_gone(e.code, msg): _DEAD.add(model); last_err = f"Model API error {e.code}: {msg}"; break
                    if e.code == 400 and body.get("response_format"): body.pop("response_format", None); continue
                    if e.code in (500, 502, 503) and attempt < 1 and not os.environ.get("BRAIN_NO_RETRY"): attempt += 1; time.sleep(10); continue
                    raise SystemExit(f"Model API error {e.code}: {msg}")
        if nojson: raise SystemExit("no OpenRouter model returned JSON (%s)" % ", ".join(nojson))
        raise SystemExit(last_err or "Model API error: no model available")

    def ask_json(self, system, prompt, **kw):
        text = self.ask(system + "\nReply with ONLY valid JSON, no prose, no code fences.", prompt, json_mode=True, **kw)
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if not m: raise SystemExit(f"Brain returned no JSON: {text[:300]}")
        return json.loads(m.group(0))
