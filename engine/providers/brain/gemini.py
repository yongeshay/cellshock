"""Gemini as the agents' brain (Google AI Studio free tier). Needs GEMINI_API_KEY."""
import json, os, re, time, urllib.request, urllib.error
from engine.providers import Provider, provider

MODELS = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"]
FALLBACK = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]
API = "https://generativelanguage.googleapis.com/v1beta"
EXHAUSTED = set()   # models whose daily free quota is used up; skipped for the rest of this run
ALL_EXHAUSTED = "Gemini: the daily free quota of every model is used up"


def _daily_quota_used_up(code, body):
    low = (body or "").lower()
    return code == 429 and ("perday" in low or "per day" in low)


def _mark_exhausted(model):
    if model not in EXHAUSTED:
        EXHAUSTED.add(model); print(f"Gemini {model}: daily free quota used up; skipping it for the rest of this run")


@provider("brain", "gemini", "Gemini (free key)", "Free on Google AI Studio's free tier. Needs GEMINI_API_KEY. News comes from the research feeds.",
          {"research_model": {"type": "select", "label": "Research model", "choices": MODELS, "default": "gemini-3.6-flash", "custom": True},
           "writer_model": {"type": "select", "label": "Script model", "choices": MODELS, "default": "gemini-3.6-flash", "custom": True},
           "web_search": {"type": "bool", "label": "Also use Google Search (may need a paid tier)", "default": False}})
class Gemini(Provider):
    can_search = False

    def _key(self):
        k = os.environ.get("GEMINI_API_KEY")
        if not k: raise SystemExit("GEMINI_API_KEY is not set (add it in GitHub → Settings → Secrets → Actions).")
        return k

    def _fallback_model(self):
        """If a model name stops existing, pick the newest available Flash model."""
        r = json.load(urllib.request.urlopen(f"{API}/models?key={self._key()}&pageSize=200", timeout=60))
        names = [m["name"].split("/")[-1] for m in r.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
        flash = [n for n in names if "flash" in n and "image" not in n and "tts" not in n and "lite" not in n]
        return sorted(flash)[-1] if flash else names[0]

    def ask(self, system, prompt, role="writer", search=False, max_tokens=8000, json_mode=False, purpose=None):
        role = {"write": "writer", "factcheck": "research", "classify": "research"}.get(role, role)   # Claude's role names
        model = self.cfg.get(f"{role}_model") or MODELS[0]
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.7}}
        if json_mode and not (search and self.cfg.get("web_search")): body["generationConfig"]["responseMimeType"] = "application/json"
        if search and self.cfg.get("web_search"): body["tools"] = [{"google_search": {}}]
        full = [model] + [m for m in FALLBACK if m != model and "lite" not in m]   # lite models write weak scripts: only as a last resort
        lite = [m for m in FALLBACK if "lite" in m]
        failed = set()   # models that gave a retryable error (404/429/503) in this round

        def live(attempt):
            first = [m for m in full if m not in EXHAUSTED]
            # lite models: after 5 attempts, or straight away when every other model's daily quota is used up
            chain = first + [m for m in lite if m not in EXHAUSTED and m not in first] if (attempt >= 5 or not first) else first
            if not chain: raise SystemExit(ALL_EXHAUSTED)
            return chain

        for attempt in range(8):
            chain = live(attempt)
            if model not in chain: model = chain[0]
            req = urllib.request.Request(f"{API}/models/{model}:generateContent?key={self._key()}", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=300))
                parts = r["candidates"][0]["content"].get("parts", [])
                return "".join(p.get("text", "") for p in parts if not p.get("thought"))
            except urllib.error.HTTPError as e:
                full_msg = e.read().decode(errors="replace"); msg = full_msg[:400]
                if _daily_quota_used_up(e.code, full_msg): _mark_exhausted(model)
                else: failed.add(model)
                chain = live(attempt)
                if e.code in (404, 429, 503):   # model gone, out of free quota or busy: try the next one
                    nxt = next((m for m in chain if m not in failed and m != model), None)
                    if nxt: print(f"Gemini {model} gave {e.code}; trying {nxt}"); model = nxt; continue
                if e.code in (429, 500, 503) and attempt < 7 and not os.environ.get("BRAIN_NO_RETRY"):
                    print(f"All models busy or out of per-minute quota; waiting {30 * (attempt + 1)} s"); time.sleep(30 * (attempt + 1)); failed.clear(); model = chain[0]; continue
                raise SystemExit(f"Gemini API error {e.code}: {msg}")
            except (KeyError, IndexError):
                if attempt < 2: time.sleep(5); continue
                raise SystemExit(f"Gemini returned no text: {str(r)[:300]}")
        raise SystemExit("Gemini: no model answered")

    def pick_image(self, question, images, role="research"):
        """Show the model several images and get back the index of the best one."""
        import base64
        parts = [{"text": question + f" There are {len(images)} images, numbered 0 to {len(images) - 1} in order. Reply with JSON {{\"best\": <number>}}."}]
        for k, b in enumerate(images):
            parts += [{"text": f"Image {k}:"}, {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}}]
        chain = [self.cfg.get(f"{role}_model") or MODELS[0]] + FALLBACK
        if all(m in EXHAUSTED for m in chain): raise SystemExit(ALL_EXHAUSTED)
        for model in chain:
            if model in EXHAUSTED: continue
            body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"maxOutputTokens": 2000, "responseMimeType": "application/json"}}
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(f"{API}/models/{model}:generateContent?key={self._key()}", data=json.dumps(body).encode(),
                                                                          headers={"content-type": "application/json"}), timeout=120))
                txt = "".join(p.get("text", "") for p in r["candidates"][0]["content"].get("parts", []) if not p.get("thought"))
                return int(json.loads(re.search(r"\{.*\}", txt, re.S).group(0))["best"])
            except urllib.error.HTTPError as e:
                full_msg = e.read().decode(errors="replace")
                if _daily_quota_used_up(e.code, full_msg): _mark_exhausted(model); continue
                if e.code in (404, 429, 503): time.sleep(4); continue
                raise
        if all(m in EXHAUSTED for m in chain): raise SystemExit(ALL_EXHAUSTED)
        return 0

    def look(self, prompt, images, role="research", purpose=None):
        """Show the model some JPEG images with a question; returns its reply text (JSON asked for)."""
        role = {"write": "writer", "factcheck": "research", "classify": "research"}.get(role, role)
        import base64
        parts = [{"text": prompt}] + [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in images]
        chain = list(dict.fromkeys([self.cfg.get(f"{role}_model") or MODELS[0]] + FALLBACK)); last = "no model answered"
        for attempt in range(2):
            if all(m in EXHAUSTED for m in chain): raise SystemExit(ALL_EXHAUSTED)
            for model in chain:
                if model in EXHAUSTED: continue
                body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"maxOutputTokens": 2000, "temperature": 0, "responseMimeType": "application/json"}}
                try:
                    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{API}/models/{model}:generateContent?key={self._key()}", data=json.dumps(body).encode(),
                                                                              headers={"content-type": "application/json"}), timeout=120))
                    return "".join(p.get("text", "") for p in r["candidates"][0]["content"].get("parts", []) if not p.get("thought"))
                except urllib.error.HTTPError as e:
                    full_msg = e.read().decode(errors="replace")
                    last = f"Gemini API error {e.code}"
                    if _daily_quota_used_up(e.code, full_msg): _mark_exhausted(model); continue
                    if e.code in (404, 429, 500, 503): time.sleep(4); continue
                    raise SystemExit(f"{last}: {full_msg[:300]}")
                except (KeyError, IndexError): last = "Gemini returned no text"
            if all(m in EXHAUSTED for m in chain): raise SystemExit(ALL_EXHAUSTED)
            if not os.environ.get("BRAIN_NO_RETRY"): time.sleep(30)
        raise SystemExit(last)

    def ask_json(self, system, prompt, **kw):
        for attempt in range(3):   # a model sometimes returns broken JSON; just ask again
            text = self.ask(system + "\nReply with ONLY valid JSON.", prompt, json_mode=True, **kw)
            m = re.search(r"[\[{].*[\]}]", text, re.S)
            try:
                if not m: raise ValueError(f"no JSON in reply: {text[:200]}")
                return json.loads(m.group(0))
            except ValueError as e:
                print("Brain reply was not valid JSON, asking again:", str(e)[:120])
        raise SystemExit("Brain returned invalid JSON three times.")
