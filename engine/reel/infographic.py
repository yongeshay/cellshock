"""Infographic renderer (v2): a reusable template driven by a scene spec.

render(spec_path, voice_dir, out_mp4, theme="light"|"dark")

Layout (1080x1920 portrait):
  top     progress dots, "<BRAND> · DATA" + scene number, big header + sub + accent rule      (y 80-470)
  middle  hero: the scene's visual elements, large, made for a phone                               (y 500-1450)
  lower   support element (stat, source card, icon row)                                             (y 1470-1600)
  bottom  caption pill: 2-4 word phrases, active word highlighted                                  (y 1650-1780)

Every element fires on a spoken word (cue). Scenes slide into each other; the camera drifts slowly; counters tick;
cards pop; a soft lofi bed is ducked under the voice.
"""
import json, math, os, re, subprocess, sys
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
GAP, TAIL, TR = 0.22, 1.0, 0.42
TAIL_LOOP = 0.35   # short end hold so the replay flows straight back into the hook            # pause after each line, end hold, transition length (s)
FONTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
_fc = {}


def font(kind, size):
    k = (kind, max(8, int(size)))
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FONTS}/Inter-{kind}.otf", k[1])
    return _fc[k]


BLACK = lambda s: font("Black", s); BOLD = lambda s: font("Bold", s); SEMI = lambda s: font("SemiBold", s)
hexc = lambda h: tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))

DEFAULT_ACCENT = "#5eead4"   # the accent the built-in themes are tuned for


def _lum(c):
    f = [(v / 255) / 12.92 if v <= 10 else (((v / 255) + .055) / 1.055) ** 2.4 for v in c]
    return .2126 * f[0] + .7152 * f[1] + .0722 * f[2]


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True); return (la + .05) / (lb + .05)


def themed(base, theme, accent):
    """Apply a profile accent. The accent itself highlights captions; on the light theme, headings use a darker
    shade of it so text stays readable (contrast >= 3:1 on the background). The default accent keeps the tuned theme."""
    T = dict(base)
    if not accent or str(accent).lower() == DEFAULT_ACCENT: return T
    h = str(accent).lstrip("#"); c = tuple(int(h[k:k + 2], 16) for k in (0, 2, 4))
    if theme == "light":
        T["cap_hi"] = c; d = c
        while contrast(d, T["bg"]) < 3.0 and max(d) > 0: d = tuple(int(v * .9) for v in d)
        T["teal"] = d
    else:
        T["teal"] = c; T["cap_hi"] = c
    return T


THEMES = {
    "light": dict(bg=(244, 246, 250), grid=(226, 231, 240), card=(255, 255, 255), shadow=(214, 220, 232), ink=(15, 23, 42), muted=(100, 116, 139),
                  teal=(13, 148, 136), pink=(219, 39, 119), red=(220, 38, 38), green=(22, 163, 74), amber=(217, 119, 6), soft=(226, 231, 240),
                  cap_bg=(15, 23, 42), cap_ink=(255, 255, 255), cap_hi=(94, 234, 212)),
    "dark": dict(bg=(8, 18, 38), grid=(19, 34, 60), card=(15, 31, 58), shadow=(4, 10, 22), ink=(238, 246, 248), muted=(143, 167, 184),
                 teal=(94, 234, 212), pink=(244, 114, 182), red=(248, 113, 113), green=(190, 242, 100), amber=(251, 191, 36), soft=(30, 50, 80),
                 cap_bg=(238, 246, 248), cap_ink=(8, 18, 38), cap_hi=(13, 148, 136)),
}


def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x): x = clamp(x); return 1 - (1 - x) ** 3
def inout(x): x = clamp(x); return 3 * x * x - 2 * x * x * x
def back(x, s=1.7): x = clamp(x) - 1; return x * x * ((s + 1) * x + s) + 1
def lerp(a, b, k): return a + (b - a) * k
def mix(c1, c2, k): return tuple(int(lerp(c1[i], c2[i], clamp(k))) for i in range(3))
norm = lambda s: re.sub(r"[^a-z0-9']", "", s.lower())


# ------------------------------------------------------------------ icons (drawn once at 400 px, then scaled)
_icons = {}


def icon_img(name, col, acc, ink):
    key = (name, col, acc, ink)
    if key in _icons: return _icons[key]
    S = 400; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = S / 2
    if name == "snake":
        from engine.reel.snake import draw_snake
        im = draw_snake(S, 0.0, 0.0, body=col, mouth=acc, ink=ink); _icons[key] = im; return im
    if name == "snake_old":
        pts = [(60 + k * 4.2, 250 + 70 * math.sin(k / 14)) for k in range(0, 60)]
        d.line(pts, fill=col, width=46, joint="curve")
        hx, hy = pts[-1]; d.ellipse([hx - 40, hy - 34, hx + 50, hy + 34], fill=col)
        d.ellipse([hx + 10, hy - 18, hx + 26, hy - 2], fill=(255, 255, 255)); d.ellipse([hx + 15, hy - 13, hx + 23, hy - 5], fill=ink)
        d.line([(hx + 48, hy + 6), (hx + 80, hy + 8)], fill=acc, width=7); d.line([(hx + 80, hy + 8), (hx + 96, hy - 4)], fill=acc, width=6); d.line([(hx + 80, hy + 8), (hx + 96, hy + 20)], fill=acc, width=6)
        for k in range(6, 55, 9): x, y = pts[k]; d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=mix(col, (255, 255, 255), .35))
    elif name == "pill":
        p = Image.new("RGBA", (S, S), (0, 0, 0, 0)); pd = ImageDraw.Draw(p)
        pd.rounded_rectangle([60, 140, 340, 260], 60, fill=acc); pd.rounded_rectangle([60, 140, 200, 260], 60, fill=col); pd.rectangle([150, 140, 200, 260], fill=col)
        pd.rounded_rectangle([90, 160, 170, 180], 10, fill=(255, 255, 255, 150))
        im = p.rotate(35, resample=Image.BICUBIC); d = ImageDraw.Draw(im)
    elif name == "vial":
        d.rounded_rectangle([140, 60, 260, 110], 12, fill=ink); d.rounded_rectangle([150, 105, 250, 345], 30, outline=ink, width=12, fill=(255, 255, 255, 60))
        d.rounded_rectangle([162, 210, 238, 333], 22, fill=acc)
        for y in (150, 185, 220, 255, 290): d.line([(150, y), (180, y)], fill=ink, width=6)
    elif name == "fridge":
        d.rounded_rectangle([110, 40, 290, 360], 26, fill=col); d.line([(110, 150), (290, 150)], fill=ink, width=10)
        d.rounded_rectangle([250, 80, 266, 128], 6, fill=ink); d.rounded_rectangle([250, 180, 266, 260], 6, fill=ink)
        for k in range(3): x = 150 + k * 32; d.line([(x, 75), (x + 14, 110)], fill=(255, 255, 255), width=8)
    elif name == "shield":
        d.polygon([(200, 40), (330, 90), (318, 230), (200, 350), (82, 230), (70, 90)], fill=col)
        d.polygon([(200, 80), (296, 116), (287, 222), (200, 312), (113, 222), (104, 116)], fill=mix(col, (255, 255, 255), .25))
        star = [(200 + (60 if k % 2 == 0 else 26) * math.cos(math.radians(-90 + k * 36)), 195 + (60 if k % 2 == 0 else 26) * math.sin(math.radians(-90 + k * 36))) for k in range(10)]
        d.polygon(star, fill=(255, 255, 255))
    elif name == "map_pin":
        d.polygon([(110, 190), (290, 190), (200, 370)], fill=col); d.ellipse([100, 40, 300, 240], fill=col); d.ellipse([160, 100, 240, 180], fill=(255, 255, 255))
    elif name == "stopwatch":
        d.rounded_rectangle([170, 20, 230, 60], 10, fill=ink); d.rectangle([190, 55, 210, 85], fill=ink)
        d.ellipse([60, 80, 340, 360], fill=col); d.ellipse([84, 104, 316, 336], fill=(255, 255, 255))
        for k in range(12):
            a = math.radians(k * 30); r0, r1 = (95, 112) if k % 3 else (85, 112)
            d.line([(200 + r0 * math.cos(a), 220 + r0 * math.sin(a)), (200 + r1 * math.cos(a), 220 + r1 * math.sin(a))], fill=ink, width=7)
    elif name == "test_tube":
        t = Image.new("RGBA", (S, S), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
        td.rounded_rectangle([160, 40, 240, 360], 40, outline=ink, width=12, fill=(255, 255, 255, 50)); td.rounded_rectangle([172, 200, 228, 348], 28, fill=acc)
        td.rounded_rectangle([145, 30, 255, 55], 10, fill=ink); td.ellipse([185, 230, 205, 250], fill=(255, 255, 255, 160))
        im = t.rotate(-20, resample=Image.BICUBIC); d = ImageDraw.Draw(im)
    elif name == "globe":
        d.ellipse([50, 50, 350, 350], fill=col)
        for k in (-80, 0, 80): d.line([(70, 200 + k), (330, 200 + k)], fill=(255, 255, 255, 140), width=6)
        d.ellipse([150, 50, 250, 350], outline=(255, 255, 255, 140), width=6); d.line([(200, 50), (200, 350)], fill=(255, 255, 255, 140), width=6)
        d.polygon([(120, 120), (180, 100), (200, 160), (150, 210), (110, 180)], fill=acc); d.polygon([(230, 210), (290, 190), (300, 260), (250, 300)], fill=acc)
    elif name == "backpack":
        d.rounded_rectangle([110, 90, 290, 360], 50, fill=col); d.rounded_rectangle([140, 230, 260, 330], 22, fill=mix(col, ink, .2))
        d.arc([150, 30, 250, 130], 180, 360, fill=ink, width=14); d.rounded_rectangle([120, 120, 280, 180], 30, fill=mix(col, (255, 255, 255), .2))
        d.rounded_rectangle([175, 250, 225, 266], 6, fill=acc)
    elif name == "dna":
        for k in range(0, 300, 22):
            y = 50 + k; a = math.sin(k / 40); x1, x2 = 200 - 100 * a, 200 + 100 * a
            d.line([(x1, y), (x2, y)], fill=mix(col, (255, 255, 255), .4), width=8)
            d.ellipse([x1 - 14, y - 14, x1 + 14, y + 14], fill=col); d.ellipse([x2 - 14, y - 14, x2 + 14, y + 14], fill=acc)
    elif name == "warning":
        d.polygon([(200, 40), (360, 340), (40, 340)], fill=col); d.rounded_rectangle([186, 130, 214, 260], 12, fill=(255, 255, 255)); d.ellipse([182, 280, 218, 316], fill=(255, 255, 255))
    elif name == "dollar":
        d.ellipse([60, 60, 340, 340], fill=col); d.text((200, 200), "$", font=BLACK(190), fill=(255, 255, 255), anchor="mm")
    elif name == "hospital":
        d.rounded_rectangle([70, 110, 330, 350], 20, fill=col); d.rectangle([170, 150, 230, 290], fill=(255, 255, 255)); d.rectangle([130, 190, 270, 250], fill=(255, 255, 255))
    else:
        d.ellipse([80, 80, 320, 320], fill=col)
    _icons[key] = im
    return im


def paste_icon(layer, name, cx, cy, size, col, acc, ink, k=1.0, rot=0.0):
    if k <= 0.01: return
    im = icon_img(name, col, acc, ink); s = max(2, int(size * k))
    im = im.resize((s, s), Image.BILINEAR)
    if rot: im = im.rotate(rot, resample=Image.BICUBIC)
    layer.alpha_composite(im, (int(cx - s / 2), int(cy - s / 2)))


# ------------------------------------------------------------------ voice timeline
class Story:
    def __init__(self, voice_dir):
        self.dir = voice_dir
        tm = json.load(open(f"{voice_dir}/timing.json")); self.lines = tm["lines"]; self.durs = tm["durs"]
        self.words = json.load(open(f"{voice_dir}/words.json"))
        self.lens = [d + GAP for d in self.durs]; self.lens[-1] += TAIL_LOOP
        self.starts = [sum(self.lens[:i]) for i in range(len(self.lens))]; self.total = sum(self.lens)

    def scene(self, t):
        i = 0
        for k, s in enumerate(self.starts):
            if t >= s: i = k
        return i

    def cue(self, i, ref, default=0.25):
        """ref: 'word' (scene i), 'sN:word' (scene N), number (seconds into scene i), or None."""
        if ref is None: return self.starts[i] + default
        if isinstance(ref, (int, float)): return self.starts[i] + float(ref)
        m = re.match(r"s(\d+):(.+)", str(ref))
        if m: i, ref = int(m.group(1)), m.group(2)
        nth = 0
        if "#" in ref: ref, nth = ref.split("#"); nth = int(nth)
        hits = [w["start"] for w in self.words[i] if norm(w["word"]).startswith(norm(ref))]
        return self.starts[i] + (hits[min(nth, len(hits) - 1)] if hits else default)


# ------------------------------------------------------------------ the renderer
class Infographic:
    def __init__(self, spec, story, theme="light"):
        self.spec, self.S, self.T = spec, story, themed(THEMES[theme], theme, spec.get("accent"))
        self.scenes = spec["scenes"]; assert len(self.scenes) == len(story.lines), "one scene per voice line"
        T = self.T
        self.base = Image.new("RGB", (W, H), T["bg"]); bd = ImageDraw.Draw(self.base)
        for x in range(0, W, 60): bd.line([(x, 0), (x, H)], fill=T["grid"], width=1)
        for y in range(0, H, 60): bd.line([(0, y), (W, y)], fill=T["grid"], width=1)
        self.sfx = []; self._caption_groups()
        if spec.get("auto_layout", True): self.layout()
        self.early_first()

    # ---- automatic layout: the writer picks WHAT to show; this decides WHERE and HOW BIG, so every scene fills the phone screen
    FULL = {"compare_table", "dotgrid", "flow", "map_us", "timeline", "end", "snake_strike"}
    HERO = {"stat": dict(y=880, size=200), "icon": dict(y=900, size=600), "donut": dict(y=930), "text": dict(y=900, size=92),
            "icon_row": dict(y=920, item_size=250, label_size=44), "stopwatch": dict(x=540, y=880, size=640), "bar_compare": dict(y=900, big=True),
            "source_card": dict(y=1120, hero=True)}
    TOP = {"stat": dict(y=720, size=170), "icon": dict(y=760, size=430), "text": dict(y=740, size=84), "icon_row": dict(y=760, item_size=210, label_size=40),
           "stopwatch": dict(x=540, y=780, size=460), "source_card": dict(y=760), "donut": dict(y=800), "bar_compare": dict(y=700, big=True)}
    BOTTOM = {"stat": dict(y=1250, size=150), "icon": dict(y=1230, size=360), "text": dict(y=1250, size=72), "icon_row": dict(y=1240, item_size=190, label_size=38),
              "stopwatch": dict(x=540, y=1230, size=380), "source_card": dict(y=1250), "bar_compare": dict(y=1120)}
    SUPPORT = {"stat": dict(y=1470, size=110), "icon": dict(y=1480, size=280), "text": dict(y=1500, size=58), "icon_row": dict(y=1480, item_size=130, label_size=32),
               "source_card": dict(y=1500), "stopwatch": dict(x=540, y=1470, size=220)}

    def layout(self):
        for sc in self.scenes:
            vis = [e for e in sc.get("visual", []) if isinstance(e, dict)]
            icons = [e for e in vis if e.get("type") == "icon"]
            if len(icons) >= 3 or (len(icons) == len(vis) == 2 and False):
                vis = [{"type": "icon_row", "items": [{"icon": e.get("name", "dna"), "label": e.get("label", ""), "cue": e.get("cue"), "color": e.get("color", "teal")} for e in icons[:4]]}] + [e for e in vis if e.get("type") != "icon"]
            full = [e for e in vis if e.get("type") in self.FULL]
            if full:
                rest = [e for e in vis if e is not full[0]]
                vis = [full[0]]
                if rest and not sc.get("support") and rest[0].get("type") in self.SUPPORT: sc["support"] = rest[0]
            vis = vis[:2]
            if len(vis) == 1 and vis[0].get("type") == "text":   # a sentence alone looks like a slide: give it a picture
                vis.insert(0, {"type": "icon", "name": self.guess_icon(sc), "color": "teal", "accent": "pink", "cue": vis[0].get("cue", 0.15)})
            slots = [self.HERO] if len(vis) == 1 else [self.TOP, self.BOTTOM]
            for e, slot in zip(vis, slots):
                if e.get("type") in slot: e.update(slot[e["type"]])
                if e.get("type") == "icon_row" and len(e.get("items", [])) <= 2: e["item_size"] = int(e.get("item_size", 200) * 1.3)
            sup = sc.get("support")
            if isinstance(sup, dict) and sup.get("type") in self.SUPPORT: sup.update(self.SUPPORT[sup["type"]])
            elif isinstance(sup, dict) and sup.get("type") not in ("stat", "text", "icon", "icon_row", "source_card"): sc["support"] = None
            sc["visual"] = vis

    WORD_ICONS = [("gene|dna|genom|crispr|cell", "dna"), ("drug|pill|antibiot|treat|dose", "pill"), ("cost|price|\\$|dollar|fund", "dollar"),
                  ("hospital|patient|clinic", "hospital"), ("world|global|countr", "globe"), ("fast|second|minute|hour|time", "stopwatch"),
                  ("danger|deadly|toxic|kill|risk|aggress|invasive", "warning"), ("protect|immun|defen|shield", "shield"), ("lab|test|sample|blood", "test_tube"),
                  ("vaccine|vial|inject", "vial"), ("venom|snake", "snake")]

    def guess_icon(self, sc):
        import re
        words = " ".join(str(sc.get(k, "")) for k in ("header", "sub", "text")).lower()
        for pat, icon in self.WORD_ICONS:
            if re.search(pat, words): return icon
        return "dna"

    def first_at(self, i, e):
        """When an element first shows something: its own cue, or for rows/flows the first item's cue."""
        if e.get("type") == "icon_row" and e.get("items"): return min(self.at(i, it.get("cue")) for it in e["items"])
        if e.get("type") == "flow": return self.at(i, (e.get("a") or {}).get("cue"))
        if e.get("type") == "bar_compare" and e.get("bars"): return min(self.at(i, b.get("cue")) for b in e["bars"])
        if e.get("type") == "timeline" and e.get("points"): return min(self.at(i, p.get("cue")) for p in e["points"])
        if e.get("type") in ("stopwatch", "donut", "compare_table", "dotgrid", "map_us"): return self.S.starts[i] + .1
        return self.at(i, e.get("cue"))

    def early_first(self):
        """Something must be on screen within ~0.6 s of every line, so no scene starts empty."""
        for i, sc in enumerate(self.scenes):
            vis = sc.get("visual") or []
            if not vis or vis[0].get("type") == "end": continue
            ats = [self.first_at(i, e) - self.S.starts[i] for e in vis]
            if min(ats) > (0.05 if i == 0 else 0.6):   # the hook must show something on the very first frame
                first = vis[ats.index(min(ats))]
                if first.get("type") == "flow": first.setdefault("a", {})["cue"] = 0.15
                elif first.get("type") == "icon_row": first["items"][0]["cue"] = 0.15
                elif first.get("type") == "bar_compare": first["bars"][0]["cue"] = 0.15
                elif first.get("type") == "timeline": first["points"][0]["cue"] = 0.15
                else: first["cue"] = 0.0 if i == 0 else 0.15

    # ---- helpers
    def at(self, i, ref, default=0.25): return self.S.cue(i, ref, default)
    def k(self, t, at, dur=0.4): return back((t - at) / dur) if t >= at else 0.0
    def color(self, name, fallback="teal"): return self.T.get(name or fallback, hexc(name) if str(name).startswith("#") else self.T[fallback])

    def card(self, d, box, k=1.0, fill=None, r=30):
        if k <= 0.01: return
        x0, y0, x1, y1 = box; cy = (y0 + y1) / 2; cx = (x0 + x1) / 2; hh = (y1 - y0) * k / 2; hw = (x1 - x0) * (0.9 + 0.1 * k) / 2
        d.rounded_rectangle([cx - hw + 8, cy - hh + 12, cx + hw + 8, cy + hh + 12], r, fill=self.T["shadow"])
        d.rounded_rectangle([cx - hw, cy - hh, cx + hw, cy + hh], r, fill=fill or self.T["card"])

    def fit(self, d, text, maxw, f0, kind=BLACK, minsize=28):
        f = kind(f0)
        while d.textlength(text, font=f) > maxw and f.size > minsize: f = kind(f.size - 4)
        return f

    # ---- elements (each draws on layer for scene i at time t)
    def el_snake_strike(self, L, d, i, e, t):
        T = self.T; at = self.at(i, e.get("cue")); k = self.k(t, self.S.starts[i] + .05, .5)
        lunge = ease((t - at) / .18) if t >= at else 0; recoil = ease((t - at - .35) / .6) if t >= at + .35 else 0
        from engine.reel.snake import draw_snake
        p = max(0.0, lunge - 0.85 * recoil); sway = (t - self.S.starts[i])
        if k > 0.01:
            s = int(980 * k); im = draw_snake(s, p, sway, body=T["green"] if self.theme_dark() else T["teal"], mouth=T["red"], ink=T["ink"])
            L.alpha_composite(im, (int(500 - s / 2), int(930 - s / 2)))
        if t >= at and t < at + .45:
            for n in range(4): y = 760 + n * 46; x = 120 + 260 * lunge - 60 * n; d.line([(x, y), (x + 150, y)], fill=T["muted"], width=8)
        if t >= at: self.sfx_once(("whoosh", at))

    def theme_dark(self): return self.T["bg"][0] < 60

    def el_icon(self, L, d, i, e, t):
        T = self.T; at = self.at(i, e.get("cue")); k = self.k(t, at, .45)
        if k <= 0: return
        self.sfx_once(("pop", at))
        bob = 10 * math.sin((t - at) * 2.4 + e.get("x", 540) / 90)
        paste_icon(L, e["name"], e.get("x", 540), e.get("y", 960) + bob, e.get("size", 420), self.color(e.get("color", "teal")), self.color(e.get("accent", "pink")), T["ink"], k, e.get("rot", 0) * (1 - min(1, (t - at) / .6)))
        if e.get("label"):
            d.text((e.get("x", 540), e.get("y", 960) + e.get("size", 420) / 2 + 40), e["label"], font=BOLD(e.get("label_size", 44)), fill=T["ink"], anchor="mm")
        if e.get("cross"):
            ca = self.at(i, e["cross"]); kc = ease((t - ca) / .3) if t >= ca else 0
            if kc:
                self.sfx_once(("thud", ca)); x, y, s = e.get("x", 540), e.get("y", 960), e.get("size", 420) * .55
                d.line([(x - s, y - s), (x - s + 2 * s * kc, y - s + 2 * s * kc)], fill=T["red"], width=26)
                if kc > .5: d.line([(x + s, y - s), (x + s - 2 * s * (kc - .5) * 2, y - s + 2 * s * (kc - .5) * 2)], fill=T["red"], width=26)

    def el_stat(self, L, d, i, e, t):
        """Count-up number. {to, from, prefix, suffix, decimals, label, range:[a,b], cue, cue2, text}"""
        T = self.T; at = self.at(i, e.get("cue")); k = self.k(t, at, .35)
        if k <= 0: return
        y = e.get("y", 1530); col = self.color(e.get("color", "ink") if e.get("color") != "ink" else None, "teal") if e.get("color") else T["ink"]
        if "text" in e: txt = e["text"]
        elif "range" in e:
            a, b = e["range"]; v1 = int(lerp(0, a, ease((t - at) / .9)))
            at2 = self.at(i, e.get("cue2")); txt = f"{v1:,}"
            if t >= at2: txt = f"{a:,} – {int(lerp(a, b, ease((t - at2) / .9))):,}"
            self.ticks(at, .9); self.ticks(at2, .9)
        else:
            v = lerp(e.get("from", 0), e["to"], ease((t - at) / e.get("dur", 1.0))); dec = e.get("decimals", 0)
            txt = f"{e.get('prefix', '')}{v:,.{dec}f}{e.get('suffix', '')}"; self.ticks(at, e.get("dur", 1.0))
        f = self.fit(d, txt, 920, e.get("size", 110))
        d.text((540, y), txt, font=f, fill=col, anchor="mm")
        if e.get("label"): d.text((540, y + f.size * .75 + 8), e["label"], font=SEMI(40), fill=T["muted"], anchor="mm")

    def el_dotgrid(self, L, d, i, e, t):
        T = self.T; n = e.get("n", 138); on1 = e.get("on", n); a1 = self.at(i, e.get("cue")); a2 = self.at(i, e.get("cue2", e.get("cue")))
        cols = e.get("cols", 12); gap = 74; r = 27; x0 = 540 - (cols - 1) * gap / 2; y0 = e.get("y", 560)
        for m in range(n):
            rr, cc = divmod(m, cols); x = x0 + cc * gap; y = y0 + rr * gap
            st = a1 + m * .012 if m < on1 else a2 + (m - on1) * .02
            kk = self.k(t, st, .3)
            col = (T["red"] if m < on1 else mix(T["red"], T["bg"], .45)) if kk else T["soft"]
            rad = r * (kk if kk else 1)
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
        if e.get("label"): d.text((540, y0 + (math.ceil(n / cols)) * gap + 10), e["label"], font=SEMI(38), fill=T["muted"], anchor="mm")
        self.ticks(a1, 1.0); self.ticks(a2, 1.0)

    def el_donut(self, L, d, i, e, t):
        T = self.T; at = min(self.at(i, e.get("cue")), self.S.starts[i] + .5); k = self.k(t, self.S.starts[i] + .1, .4)
        if k <= 0: return
        cx, cy, R = 540, e.get("y", 930), 300 * min(1, k)
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=T["soft"], width=70)
        frac = e["value"] / 100 * ease((t - at) / 1.2) if t >= at else 0
        if frac > 0: d.arc([cx - R, cy - R, cx + R, cy + R], -90, -90 + 360 * frac, fill=self.color(e.get("color", "teal")), width=70)
        d.text((cx, cy), f"{round(frac * 100)}%", font=BLACK(170), fill=T["ink"], anchor="mm")
        if t >= at: self.ticks(at, 1.2)

    def el_compare_table(self, L, d, i, e, t):
        """Persistent comparison table: cells carry cues that may point to earlier scenes ('s3:cold')."""
        T = self.T; y0, y1 = e.get("y0", 560), e.get("y1", 1400)
        n = max(1, len(e.get("rows", [])))
        if (y1 - y0 - 160) / n > 230:   # few rows: shrink the card to fit them and centre it, so it never looks empty
            hgt = 160 + 230 * n + 20; y0 = int(960 - hgt / 2); y1 = y0 + hgt
        self.card(d, (70, y0, 1010, y1), self.k(t, self.S.starts[i] + .05, .45) if e.get("animate_in") else 1.0)
        cols = e["cols"]; cx = [600, 860]; rows = e["rows"]; rh = (y1 - y0 - 160) / len(rows)
        for c, col in enumerate(cols):
            kk = self.k(t, self.at(i, col.get("cue")), .4)
            if kk: d.text((cx[c], y0 + 85), col["text"], font=self.fit(d, col["text"], 240, int((44 if c == 0 else 56) * min(1.2, kk))), fill=T["ink"] if c == 0 else T["teal"], anchor="mm")
        for r, row in enumerate(rows):
            y = y0 + 170 + r * rh + rh / 2
            d.line([(110, y - rh / 2), (970, y - rh / 2)], fill=T["soft"], width=3)
            d.text((115, y), row["label"], font=self.fit(d, row["label"], 340, 42, BOLD, 26), fill=T["ink"], anchor="lm")
            for c, cell in enumerate(row["cells"]):
                if not cell: continue
                at = self.at(i, cell.get("cue")); kk = self.k(t, at, .4)
                if not kk: continue
                if at > self.S.starts[i]: self.sfx_once(("pop", at))
                tone = {"bad": T["red"], "good": T["green"], "na": T["muted"]}[cell.get("tone", "na")]
                bw, bh = 120 * kk, 44 * kk
                d.rounded_rectangle([cx[c] - bw, y - bh, cx[c] + bw, y + bh], 24, fill=mix(tone, T["card"], .78))
                d.text((cx[c], y), cell["text"], font=BLACK(int(42 * min(1.1, kk)) + 1), fill=tone, anchor="mm")

    def el_timeline(self, L, d, i, e, t):
        T = self.T; y = e.get("y", 900); x0, x1 = 120, 960; k0 = ease((t - self.S.starts[i] - .1) / .6)
        d.line([(x0, y), (x0 + (x1 - x0) * k0, y)], fill=T["soft"], width=16)
        for p in e["points"]:
            at = self.at(i, p.get("cue")); kk = self.k(t, at, .4)
            if not kk: continue
            self.sfx_once(("pop", at)); x = lerp(x0, x1, p["at"]); col = self.color(p.get("color", "teal"))
            if p.get("fill_from") is not None:
                fx = lerp(x0, x1, p["fill_from"]); kk2 = ease((t - at) / 1.0); d.line([(fx, y), (lerp(fx, x, kk2), y)], fill=col, width=16)
            rr = 34 * min(1.1, kk); d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col)
            above = p.get("above", False); ty = y - 110 if above else y + 100
            f = self.fit(d, p["label"], 300, 44, BOLD)
            d.text((x, ty), p["label"], font=f, fill=T["ink"], anchor="mm")
            if p.get("sub"): d.text((x, ty + 52), p["sub"], font=SEMI(34), fill=T["muted"], anchor="mm")
            if p.get("icon"): paste_icon(L, p["icon"], x, y - 230 if not above else y + 230, 240, col, T["pink"], T["ink"], kk)

    def el_map_us(self, L, d, i, e, t):
        T = self.T; k = self.k(t, self.S.starts[i] + .05, .5)
        if k <= 0: return
        pts = [(.02, .14), (.30, .10), (.55, .13), (.62, .22), (.75, .18), (.84, .10), (.98, .05), (.93, .24), (.87, .36), (.86, .50), (.80, .65), (.84, .90),
               (.77, .74), (.70, .69), (.58, .76), (.48, .88), (.40, .73), (.30, .71), (.16, .63), (.10, .52), (.04, .36)]
        bx, by, bw, bh = 90, 640, 900, 560; s = .92 + .08 * min(1, k)
        poly = [(540 + (bx + px * bw - 540) * s, 920 + (by + py * bh - 920) * s) for px, py in pts]
        d.polygon(poly, fill=T["soft"], outline=T["muted"]); d.line(poly + [poly[0]], fill=T["muted"], width=4)
        ca = [(.02, .14), (.12, .15), (.10, .40), (.22, .58), (.16, .63), (.10, .52), (.04, .36)]
        at = self.at(i, e.get("cue")); kk = self.k(t, at, .4)
        if kk:
            cap = [(540 + (bx + px * bw - 540) * s, 920 + (by + py * bh - 920) * s) for px, py in ca]
            d.polygon(cap, fill=mix(T["teal"], T["soft"], 1 - min(1, kk)))
            px, py = 540 + (bx + .09 * bw - 540) * s, 920 + (by + .42 * bh - 920) * s
            drop = (1 - ease((t - at) / .45)) * 260
            paste_icon(L, "map_pin", px, py - 70 - drop, 150, T["pink"], T["pink"], T["ink"], 1)
            self.sfx_once(("pop", at + .4))
        if e.get("card"):
            ca2 = self.at(i, e["card"].get("cue")); kc = self.k(t, ca2, .4)
            if kc:
                self.card(d, (420, 1270, 1000, 1440), kc)
                if kc > .6:
                    d.text((460, 1325), e["card"]["title"], font=BLACK(64), fill=T["ink"], anchor="lm")
                    d.text((460, 1395), e["card"]["sub"], font=SEMI(36), fill=T["muted"], anchor="lm")

    def el_flow(self, L, d, i, e, t):
        """A -> B with animated dots travelling (e.g. funding into the pill)."""
        T = self.T; a, b = e["a"], e["b"]; ya, yb = 640, 1250
        ka = self.k(t, self.at(i, a.get("cue")), .45); kb = self.k(t, self.at(i, b.get("cue")), .45)
        paste_icon(L, a["icon"], 540, ya, 380, self.color(a.get("color", "teal")), T["pink"], T["ink"], ka)
        if ka: d.text((540, ya + 210), a["label"], font=BLACK(52), fill=T["ink"], anchor="mm")
        af = self.at(i, e.get("cue")); kf = ease((t - af) / .6) if t >= af else 0
        if kf:
            yy0, yy1 = ya + 255, yb - 235; d.line([(540, yy0), (540, lerp(yy0, yy1, kf))], fill=T["teal"], width=14)
            if kf > .95: d.polygon([(500, yy1 - 10), (580, yy1 - 10), (540, yy1 + 40)], fill=T["teal"])
            for n in range(5):
                ph = ((t - af) * .9 + n / 5) % 1; y = lerp(yy0, yy1, ph); (paste_icon(L, "dollar", 540 + 70 * math.sin(ph * 6), y, 96, T["green"], T["green"], T["ink"], kf) if e.get("particles") == "dollar" else d.ellipse([540 + 60 * math.sin(ph * 6) - 16, y - 16, 540 + 60 * math.sin(ph * 6) + 16, y + 16], fill=T["teal"]))
            self.sfx_once(("whoosh", af))
        paste_icon(L, b["icon"], 540, yb, 420, self.color(b.get("color", "teal")), self.color("pink"), T["ink"], kb)
        if kb: d.text((540, yb + 190), b["label"], font=BLACK(52), fill=T["ink"], anchor="mm")

    def el_stopwatch(self, L, d, i, e, t):
        T = self.T; k = self.k(t, self.S.starts[i] + .05, .45)
        if k <= 0: return
        cx, cy, sz = e.get("x", 540), e.get("y", 860), e.get("size", 560)
        paste_icon(L, "stopwatch", cx, cy, sz, T["teal"], T["pink"], T["ink"], k)
        if k > .9:
            ang = math.radians(-90 + (t - self.S.starts[i]) * 220); r = sz * .25; ccy = cy + sz * .05
            d.line([(cx, ccy), (cx + r * math.cos(ang), ccy + r * math.sin(ang))], fill=T["red"], width=12)
            d.ellipse([cx - 16, ccy - 16, cx + 16, ccy + 16], fill=T["ink"])

    def el_bar_compare(self, L, d, i, e, t):
        T = self.T; bars = e["bars"]; mx = max(b["value"] for b in bars) or 1; n = len(bars)
        big = e.get("big", False); step = 290 if big else 120; bh = 110 if big else 48; ls = 60 if big else 36; vs = 72 if big else 40
        y0 = e.get("y", 1220) - (step * (n - 1) / 2 if big else 0)
        for m, b in enumerate(bars):
            at = self.at(i, b.get("cue")); kk = ease((t - at) / .8) if t >= at else 0
            y = y0 + m * step; d.text((110, y - bh / 2 - 34), b["label"], font=BOLD(ls), fill=T["ink"], anchor="lm")
            full = 680 if big else 760; w = full * b["value"] / mx * kk
            d.rounded_rectangle([110, y - bh / 2, 110 + full, y + bh / 2], bh // 2, fill=T["soft"])
            if w > bh: d.rounded_rectangle([110, y - bh / 2, 110 + w, y + bh / 2], bh // 2, fill=self.color(b.get("color", "teal")))
            if kk > .5: d.text((110 + full + 30, y), b.get("value_text", str(b["value"])), font=BLACK(vs), fill=T["ink"], anchor="lm")
            if kk: self.sfx_once(("pop", at))

    def el_icon_row(self, L, d, i, e, t):
        T = self.T; items = e["items"]; n = len(items); y = e.get("y", 1500); gap = 900 / n
        for m, it in enumerate(items):
            at = self.at(i, it.get("cue")); kk = self.k(t, at, .4)
            if not kk: continue
            self.sfx_once(("pop", at)); x = 90 + gap * (m + .5)
            sz = e.get("item_size", it.get("size", 130)); paste_icon(L, it["icon"], x, y - sz * .12, sz, self.color(it.get("color", "teal")), self.color(it.get("accent", "pink")), T["ink"], kk)
            if it.get("label"): d.text((x, y + sz * .5 + 10), it["label"], font=self.fit(d, it["label"], gap - 20, e.get("label_size", 34), BOLD, 22), fill=T["ink"], anchor="mm")

    def el_source_card(self, L, d, i, e, t):
        T = self.T; at = self.at(i, e.get("cue")); kk = self.k(t, at, .4)
        if not kk: return
        y = e.get("y", 1520)
        if e.get("hero"):
            paste_icon(L, "dna", 540, 700, 380, T["teal"], T["pink"], T["ink"], kk)
            f = self.fit(d, e["source"], 940, 96); d.text((540, 960), e["source"], font=f, fill=T["ink"], anchor="mm")
        self.card(d, (110, y - 70, 970, y + 70), kk, r=24)
        if kk > .7:
            d.rounded_rectangle([140, y - 34, 220, y + 34], 12, fill=T["teal"]); d.text((180, y), "SRC", font=BLACK(26), fill=T["card"], anchor="mm")
            d.text((250, y - 18), e["source"], font=BLACK(38), fill=T["ink"], anchor="lm")
            d.text((250, y + 26), e["title"], font=SEMI(30), fill=T["muted"], anchor="lm")

    def el_text(self, L, d, i, e, t):
        T = self.T; at = self.at(i, e.get("cue")); kk = self.k(t, at, .35)
        if not kk: return
        kind = BLACK if e.get("weight") != "bold" else BOLD; size = e.get("size", 64); words = str(e["text"]).split()
        f = kind(size); lines = [""]
        for w in words:
            trial = (lines[-1] + " " + w).strip()
            if d.textlength(trial, font=f) > 900 and lines[-1]: lines.append(w)
            else: lines[-1] = trial
        if len(lines) > 3: f = self.fit(d, e["text"], 920, size, kind); lines = [e["text"]]
        dy = (1 - min(1, kk)) * 40; lh = f.size * 1.15; y0 = e.get("y", 1520) - lh * (len(lines) - 1) / 2
        for n, ln in enumerate(lines):
            d.text((e.get("x", 540), y0 + n * lh + dy), ln, font=f, fill=self.color(e["color"]) if e.get("color") else T["ink"], anchor="mm")

    def el_end(self, L, d, i, e, t):
        name = self.spec.get("brand", "").split("·")[0].strip(); first = (name.split() or ["Follow"])[0]
        T = self.T; k1 = self.k(t, self.at(i, "Follow"), .4); k2 = self.k(t, self.at(i, first), .45)
        if k2:
            for m, nm in enumerate(["dna", "pill", "vial", "globe", "test_tube", "snake"]):
                tt = t - self.S.starts[i]; row = m % 2; x = 140 + ((m // 2) * 400 + tt * 60 * (1 if row else -1)) % 1200 - 60
                paste_icon(L, nm, x, (560 if row == 0 else 1720) + 18 * math.sin(tt * 2 + m), 170, T["teal"], T["pink"], T["ink"], min(1, k2))
        if k1: d.text((540, 820), "FOLLOW", font=BLACK(int(70 * min(1.1, k1))), fill=T["muted"], anchor="mm")
        if k2:
            d.text((540, 960), name.upper(), font=self.fit(d, name.upper(), 960, int(140 * min(1.08, k2))), fill=T["teal"], anchor="mm")
            d.text((540, 1090), self.spec.get("tagline", ""), font=BOLD(46), fill=T["ink"], anchor="mm")

    # ---- sound bookkeeping
    def sfx_once(self, ev):
        key = (ev[0], round(ev[1], 2))
        if key not in self._seen: self._seen.add(key); self.sfx.append(ev)

    def ticks(self, at, dur):
        for n in range(int(dur / .08)): self.sfx_once(("tick", at + n * .08))

    # ---- layers
    def header(self, d, i, t):
        T = self.T; sc = self.scenes[i]; k = ease((t - self.S.starts[i]) / .45)
        d.text((90, 210), (self.spec.get("brand", "").upper() + " · DATA") if "·" not in self.spec.get("brand", "") else self.spec["brand"], font=BLACK(32), fill=T["teal"], anchor="lm")
        d.text((990, 210), f"{i + 1:02d}/{len(self.scenes):02d}", font=BOLD(32), fill=T["muted"], anchor="rm")
        if sc.get("header"):
            f = self.fit(d, sc["header"], 900, 104)
            d.text((90 - 40 * (1 - k), 320), sc["header"], font=f, fill=T["ink"], anchor="lm")
        if sc.get("sub"): d.text((92, 405), sc["sub"], font=SEMI(42), fill=T["muted"], anchor="lm")
        if sc.get("header"): d.rounded_rectangle([90, 445, 90 + 200 * k, 457], 6, fill=T["teal"])

    def content(self, i, t):
        L = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(L)
        self.header(d, i, t)
        for e in self.scenes[i].get("visual", []) + ([self.scenes[i]["support"]] if self.scenes[i].get("support") else []):
            getattr(self, "el_" + e["type"])(L, d, i, e, t)
        if self.scenes[i].get("follow_tag"): self.follow_tag(d, i, t)
        d.text((540, 1868), "AI voice · animated explainer", font=SEMI(26), fill=self.T["muted"], anchor="mm")
        z = 1.0 + .022 * (t - self.S.starts[i]) / self.S.lens[i]
        if z > 1.001:
            L = L.resize((int(W * z), int(H * z)), Image.BILINEAR); L = L.crop(((L.width - W) // 2, (L.height - H) // 2, (L.width - W) // 2 + W, (L.height - H) // 2 + H))
        return L

    def follow_tag(self, d, i, t):
        """Loop ending: a quiet follow tag on the last line instead of a spoken 'follow' scene."""
        T = self.T; k = self.k(t, self.S.starts[i] + .5, .4)
        if not k: return
        name = self.spec.get("brand", "").split("·")[0].strip().upper(); f = BLACK(44); txt = f"FOLLOW {name}"
        w = d.textlength(txt, font=f) / 2 + 50; y = 1555 + (1 - min(1, k)) * 30
        d.rounded_rectangle([540 - w, y - 42, 540 + w, y + 42], 42, fill=T["teal"]); d.text((540, y), txt, font=f, fill=T["card"], anchor="mm")

    def _caption_groups(self):
        self.groups = []
        for i, words in enumerate(self.S.words):
            g, cur = [], []
            for k, w in enumerate(words):
                cur.append(k)
                if len(cur) >= 4 or w["word"][-1] in ".,?!:" or (len(cur) >= 3 and len(" ".join(words[j]["word"] for j in cur)) > 20): g.append(cur); cur = []
            if cur: g.append(cur)
            self.groups.append(g)

    def caption(self, im, t):
        T = self.T; S = self.S; i = S.scene(t); lt = t - S.starts[i]; words = S.words[i]
        if self.scenes[i].get("no_captions"): return
        g = None
        for gr in self.groups[i]:
            if words[gr[0]]["start"] <= lt + .02: g = gr
        if g is None or lt > words[g[-1]]["end"] + .45: return
        d = ImageDraw.Draw(im); f = BOLD(66); gap = d.textlength(" ", font=f)
        toks = [words[k]["word"] for k in g]; tw = sum(d.textlength(x, font=f) for x in toks) + gap * (len(toks) - 1)
        if tw > 940: f = BOLD(56); gap = d.textlength(" ", font=f); tw = sum(d.textlength(x, font=f) for x in toks) + gap * (len(toks) - 1)
        k = back((lt - words[g[0]]["start"]) / .2); y = 1715
        pw = tw / 2 + 44
        d.rounded_rectangle([540 - pw, y - 62 * min(1, k), 540 + pw, y + 62 * min(1, k)], 62, fill=T["cap_bg"])
        if k < .6: return
        x = 540 - tw / 2
        for kk, w in zip(g, toks):
            active = words[kk]["start"] <= lt and (kk + 1 >= len(words) or words[kk + 1]["start"] > lt)
            d.text((x, y), w, font=f, fill=T["cap_hi"] if active else T["cap_ink"], anchor="lm"); x += d.textlength(w, font=f) + gap

    def progress(self, im, t):
        T = self.T; d = ImageDraw.Draw(im); n = len(self.scenes); i = self.S.scene(t); gap = 52; x0 = 540 - (n - 1) * gap / 2
        frac = (t - self.S.starts[i]) / self.S.lens[i]
        for m in range(n):
            x = x0 + m * gap
            if m < i: d.ellipse([x - 9, 111, x + 9, 129], fill=T["teal"])
            elif m == i: d.rounded_rectangle([x - 18, 110, x + 18, 130], 10, fill=T["soft"]); d.rounded_rectangle([x - 18, 110, x - 18 + 36 * frac, 130], 10, fill=T["teal"])
            else: d.ellipse([x - 9, 111, x + 9, 129], fill=T["soft"])

    def frame(self, t):
        S = self.S; i = S.scene(t); im = self.base.copy().convert("RGBA"); lt = t - S.starts[i]
        if i > 0 and lt < TR:
            k = inout(lt / TR); prev = self.content(i - 1, S.starts[i] - 1 / FPS); cur = self.content(i, t)
            im.alpha_composite(prev, (int(-W * k), 0)); im.alpha_composite(cur, (int(W * (1 - k)), 0))
            self.sfx_once(("whoosh", S.starts[i]))
        else:
            im.alpha_composite(self.content(i, t))
        im = im.convert("RGB"); self.progress(im, t); self.caption(im, t)
        if t < .25: im = Image.blend(Image.new("RGB", (W, H), self.T["bg"]), im, t / .25)
        return im

    # ---- output
    def render(self, out, music=None, music_level=0.15):
        self._seen = set(); work = os.path.join(os.path.dirname(os.path.abspath(out)), "ig_" + os.path.basename(out)[:-4]); os.makedirs(work, exist_ok=True); files = []
        S = self.S
        for i in range(len(S.lens)):
            f = f"{work}/s{i:02d}.mp4"; tmp = f + ".tmp.mp4"
            p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
            n0 = int(round(S.starts[i] * FPS)); n1 = int(round((S.starts[i] + S.lens[i]) * FPS))
            for n in range(n0, n1): p.stdin.write(self.frame(n / FPS).tobytes())
            p.stdin.close()
            if p.wait(): sys.exit(f"scene {i} failed")
            os.replace(tmp, f); files.append(f); print("scene", i, "done", flush=True)
        self.mix(f"{work}/mix.wav", music, music_level)
        open(f"{work}/list.txt", "w").write("".join(f"file '{f}'\n" for f in files))
        subprocess.run(f"ffmpeg -y -loglevel error -f concat -safe 0 -i {work}/list.txt -c copy {work}/v.mp4 && ffmpeg -y -loglevel error -i {work}/v.mp4 -i {work}/mix.wav "
                       f"-map 0:v -map 1:a -c:v copy -af loudnorm=I=-13:TP=-1.2:LRA=11 -ar 48000 -c:a aac -b:a 192k -shortest -movflags +faststart {out}.tmp.mp4 && mv {out}.tmp.mp4 {out}",
                       shell=True, check=True)
        return out

    def mix(self, path, music, level):
        S = self.S; SR = 24000; n = int(S.total * SR) + SR; voice = np.zeros(n); rng = np.random.default_rng(2)
        for i in range(len(S.lines)):
            v, sr = sf.read(f"{S.dir}/vo_{i}.wav")
            if v.ndim > 1: v = v.mean(1)
            if sr != SR: v = np.interp(np.linspace(0, len(v) - 1, int(len(v) * SR / sr)), np.arange(len(v)), v)
            s0 = int(S.starts[i] * SR); voice[s0:s0 + len(v)] += v[: n - s0]
        mus = np.zeros(n)
        if music and os.path.exists(music):
            m, msr = sf.read(music)
            if m.ndim > 1: m = m.mean(1)
            m = np.interp(np.linspace(0, len(m) - 1, int(len(m) * SR / msr)), np.arange(len(m)), m); m = m / (np.abs(m).max() + 1e-9)
            xf = int(1.5 * SR); out = m.copy()
            while len(out) < n:   # loop with a crossfade
                fade = np.linspace(0, 1, xf); out[-xf:] = out[-xf:] * (1 - fade) + m[:xf] * fade; out = np.concatenate([out, m[xf:]])
            env = np.convolve(np.abs(voice), np.ones(2400) / 2400, "same"); duck = 1 - .65 * np.minimum(1, env / (env.max() * .3 + 1e-9))
            mus = out[:n] * duck * level
        fx = np.zeros(n)
        for kind, at in self.sfx:
            s0 = int(at * SR)
            if s0 >= n: continue
            if kind == "whoosh":
                L = int(.35 * SR); x = np.arange(L) / SR; sig = .16 * np.convolve(rng.standard_normal(L), np.ones(18) / 18, "same") * np.sin(np.pi * x / .35) ** 2
            elif kind == "pop":
                x = np.arange(int(.09 * SR)) / SR; sig = .16 * np.sin(2 * np.pi * 620 * x * (1 + 1.5 * np.exp(-x * 40))) * np.exp(-x * 45)
            elif kind == "tick":
                x = np.arange(int(.03 * SR)) / SR; sig = .05 * np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 160)
            elif kind == "thud":
                x = np.arange(int(.3 * SR)) / SR; sig = .35 * np.sin(2 * np.pi * (50 + 70 * np.exp(-x * 25)) * x) * np.exp(-x * 11)
            else: continue
            fx[s0:s0 + len(sig)] += sig[: n - s0]
        t = np.arange(n) / SR; out = (voice + mus + fx) * np.clip((S.total - t) / .8, 0, 1)
        out = out[: int(S.total * SR)]; sf.write(path, out / (np.abs(out).max() + 1e-9) * .9, SR)


def render(spec_path, voice_dir, out_mp4, theme="light", music=None, music_level=0.15):
    spec = json.load(open(spec_path)); S = Story(voice_dir)
    g = Infographic(spec, S, theme); g._seen = set()
    return g.render(out_mp4, music or spec.get("music"), music_level)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("voice"); ap.add_argument("out"); ap.add_argument("--theme", default="light")
    ap.add_argument("--frames", help="comma list of seconds: save stills instead of rendering")
    a = ap.parse_args()
    if a.frames:
        g = Infographic(json.load(open(a.spec)), Story(a.voice), a.theme); g._seen = set()
        for s in a.frames.split(","): g.frame(float(s)).save(f"{a.out}_{s}.png")
    else:
        render(a.spec, a.voice, a.out, a.theme)
