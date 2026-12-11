"""Channel profiles. Every brand read in the engine goes through here.

profiles/index.json  -> {"default": "<id>", "profiles": [{"id", "name"}]}
profiles/<id>.json   -> {id, name, niche, audience, tagline, accent, rules[], banned[], voice, ...optional colors/bg/floor}
A run stores only `profileId`; a run without one (older runs) uses the index default."""
import colorsys, hashlib, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "profiles")
FALLBACK_ID = "cellshock"
SAFE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def index(folder=None):
    try: return json.load(open(os.path.join(folder or DIR, "index.json")))
    except (OSError, ValueError): return {"default": FALLBACK_ID, "profiles": []}


def default_id(folder=None): return index(folder).get("default") or FALLBACK_ID


def load(pid=None, folder=None):
    """The profile for `pid`; a missing, unsafe or unknown id falls back to the default profile, never an error."""
    folder = folder or DIR
    for cand in (pid, default_id(folder), FALLBACK_ID):
        if cand and SAFE.match(str(cand)):
            try: return normalize(json.load(open(os.path.join(folder, f"{cand}.json"))), cand)
            except (OSError, ValueError): continue
    return normalize({}, FALLBACK_ID)


def normalize(p, pid):
    p = dict(p); p.setdefault("id", pid)
    for k in ("name", "niche", "audience", "tagline", "voice"): p[k] = p.get(k) or ""
    p["accent"] = p.get("accent") or "#5eead4"
    for k in ("rules", "banned"):
        v = p.get(k) or []
        p[k] = [s.strip() for s in (v if isinstance(v, list) else re.split(r"(?<=[.!?])\s+", str(v))) if str(s).strip()]
    return p


def brand(p):
    """The `brand` dict the agents and renderers read, built only from the profile."""
    rules = list(p["rules"])
    if p["niche"]: rules.insert(0, f"Niche: {p['niche']}.")
    if p["audience"]: rules.insert(1 if p["niche"] else 0, f"Audience: {p['audience']}.")
    if p["banned"]: rules.append("Never use these words: " + ", ".join(p["banned"]) + ".")
    b = {"id": p.get("floor") or p["id"], "profileId": p["id"], "name": p["name"], "tagline": p["tagline"], "accent": p["accent"],
         "rules": " ".join(rules), "rules_list": p["rules"], "banned": p["banned"], "niche": p["niche"], "audience": p["audience"], "voice": p["voice"]}
    a = p["accent"]
    b["colors"] = {**default_colors(a), **(p.get("colors") or {})}
    b["bg"] = p.get("bg") or default_bg(a)
    return b


def _hex(c): return tuple(int(str(c).lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
def _mix(a, b, t): return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(_hex(a), _hex(b)))


def default_colors(accent):
    """Overlay palette for a profile with no `colors` (teal is the accent; the rest are fixed so ticks, crosses and tags stay distinct)."""
    return {"teal": accent, "lime": "#bef264", "pink": "#f472b6", "sky": "#7dd3fc", "white": "#f0f8fa"}


def default_bg(accent):
    """Two dark background stops tinted by the accent (never black, always readable under white text)."""
    return [_mix("#060c1a", accent, .12), _mix("#030a14", accent, .08)]


def apply_voice(settings, p):
    """A profile's voice (a voice id, or a dict of voice settings) overrides studio.yaml for its runs."""
    v = p.get("voice")
    if not v: return settings
    if not isinstance(v, dict) and (settings.get("voice") or {}).get("provider", "kokoro") != "kokoro": return settings   # a bare id is a Kokoro voice
    out = dict(settings); out["voice"] = {**(settings.get("voice") or {}), **(v if isinstance(v, dict) else {"voice": v})}
    return out


# ---------- profiles made from a niche analysis (derived-brief runs) ----------
def slugify(text, limit=40):
    """'Dental health & teeth!' -> 'dental-health-teeth' (a safe profile id; '' when nothing usable is left)."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")[:limit].strip("-")
    return s if SAFE.match(s) else ""


def accent_for(slug):
    """A pleasant accent colour that depends only on the slug (same niche, same colour, every time)."""
    h = int(hashlib.md5(slug.encode()).hexdigest()[:8], 16) % 360
    r, g, b = colorsys.hls_to_rgb(h / 360, 0.62, 0.65)
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))


def _list(v): return [str(x).strip() for x in (v if isinstance(v, list) else [v] if v else []) if str(x).strip()]


def from_niche(niche, report=None):
    """The profile dict for a niche. `report` (the niche analysis) may carry tagline, audience, rules (list), banned (list), voice; anything missing gets a generic value."""
    slug = slugify(niche); report = report if isinstance(report, dict) else {}
    if not slug: raise ValueError(f"Cannot make a profile id from niche {niche!r}")
    name = " ".join(w.capitalize() for w in slug.split("-"))
    rules = _list(report.get("rules")) or [f"Explain real, recent {niche} stories so anyone can follow.", "Use only facts that the source states.", "Say what it is not.", "30-60 seconds."]
    p = {"id": slug, "name": str(report.get("name") or name), "niche": str(niche).strip(), "audience": str(report.get("audience") or f"curious people interested in {niche}"),
         "tagline": str(report.get("tagline") or f"{niche}, explained"), "accent": accent_for(slug), "rules": rules, "banned": _list(report.get("banned"))}
    if report.get("voice"): p["voice"] = report["voice"]
    return p


def _write_atomic(path, text):
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def ensure_from_niche(niche, report=None, folder=None):
    """The profile id for a niche. An existing profiles/<slug>.json is reused and never overwritten. Otherwise it is created the way the Studio's create does:
    the index entry is written first, then the profile file; if the file write fails the index is put back exactly as it was and the error is raised.
    Returns (id, created)."""
    folder = folder or DIR; slug = slugify(niche)
    if not slug: raise ValueError(f"Cannot make a profile id from niche {niche!r}")
    path = os.path.join(folder, f"{slug}.json")
    if os.path.exists(path): return slug, False
    p = from_niche(niche, report); os.makedirs(folder, exist_ok=True)
    ipath = os.path.join(folder, "index.json")
    try:
        with open(ipath) as fh: orig = fh.read()
    except OSError: orig = None
    idx = index(folder)
    if not any(e.get("id") == slug for e in idx.get("profiles", [])):
        idx = {**idx, "profiles": [*idx.get("profiles", []), {"id": slug, "name": p["name"]}]}; idx.setdefault("default", FALLBACK_ID)
        _write_atomic(ipath, json.dumps(idx, indent=2) + "\n")
    try:
        _write_atomic(path, json.dumps(p, indent=2) + "\n")
    except BaseException:
        if orig is None:
            try: os.remove(ipath)
            except OSError: pass
        else: _write_atomic(ipath, orig)
        raise
    return slug, True
