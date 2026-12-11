"""Reel: turns scenes + voice + word timings + art into a finished vertical video.
Craft layer: AI art (or drawn background) with slow camera push, punch-in on cuts, flash cuts, word-synced kinetic captions,
overlays that appear on the word that names them, progress bar, brand chrome, music with ducking, sound effects on cue words,
loudness normalised for social platforms."""
import json, math, os, random, re, subprocess
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, PAD = 1080, 1920, 0.35
FONTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts")
_fc = {}
def font(name, size):
    k = (name, int(size))
    if k not in _fc: _fc[k] = ImageFont.truetype(os.path.join(FONTS, f"Inter-{name}.otf"), int(size))
    return _fc[k]
BLACK = lambda s: font("Black", s); BOLD = lambda s: font("Bold", s); SEMI = lambda s: font("SemiBold", s)
hexrgb = lambda h: tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
def ease(x): x = max(0.0, min(1.0, x)); return 1 - (1 - x) ** 3
def seg(t, a, b): return ease((t - a) / (b - a)) if b > a else float(t >= a)
def back(x, s=1.7): x = max(0.0, min(1.0, x)) - 1; return x * x * ((s + 1) * x + s) + 1
def pop(t, at, dur=.3): return back((t - at) / dur) if t >= at else 0
def A(c, a): return tuple(c[:3]) + (int(255 * max(0, min(1, a))),)
norm = lambda s: re.sub(r"[^a-z0-9']", "", s.lower())


class Reel:
    def __init__(self, folder, scenes, words, durs, brand, render_cfg, music):
        self.f, self.scenes, self.WORDS, self.brand, self.rc, self.music = folder, scenes, words, brand, render_cfg, music
        self.FPS = int(render_cfg.get("fps", 30))
        self.durs = [round((d + PAD) * self.FPS) / self.FPS for d in durs]
        self.starts = [sum(self.durs[:i]) for i in range(len(self.durs))]; self.total = sum(self.durs)
        col = brand.get("colors", {}); self.C = {k: hexrgb(v) for k, v in col.items()}
        self.accent = hexrgb(brand.get("accent", "#5eead4")); self.white = self.C.get("white", (240, 248, 250))
        c0, c1 = [hexrgb(x) for x in brand.get("bg", ["#081226", "#041e2c"])]
        self.base = Image.new("RGB", (W, H)); bd = ImageDraw.Draw(self.base)
        for y in range(H):
            f = y / H; bd.line([(0, y), (W, y)], fill=tuple(int(c0[i] + (c1[i] - c0[i]) * f) for i in range(3)))
        g = Image.new("L", (900, 900)); gd = ImageDraw.Draw(g)
        for r in range(450, 0, -6): gd.ellipse([450 - r, 450 - r, 450 + r, 450 + r], fill=int(115 * (1 - r / 450) ** 2))
        self.glow = g.filter(ImageFilter.GaussianBlur(30)); self.glow_col = Image.new("RGB", (900, 900), tuple(int(v * .45) for v in self.accent))
        rnd = random.Random(7)
        self.parts = [(rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(3, 9), rnd.uniform(15, 45), rnd.uniform(0, 6.28)) for _ in range(55)]
        sh = Image.new("L", (1, H))
        for y in range(H):
            a = max(0, (y - 1280) / 360) if y > 1280 else max(0, (260 - y) / 260) * .6
            sh.putpixel((0, y), int(255 * min(.78, a)))
        self.shade = sh.resize((W, H)); self.black = Image.new("RGB", (W, H))
        self.art = {}; self.clips = {}
        for i, s in enumerate(scenes):
            layers = []
            for suffix, at in (("a", 0), ("b", self.cue(i, (s.get("art2") or {}).get("cue")) if s.get("art2") else None)):
                p = f"{folder}/art/{i:02d}{suffix}.png"
                if at is not None and os.path.exists(p): layers.append((self._cover(Image.open(p).convert("RGB")), at))
            if layers: self.art[i] = layers
            cp = f"{folder}/clips/{i:02d}.mp4"
            if os.path.exists(cp): self.clips[i] = cp   # streamed frame by frame while rendering (no big memory use)
        self.minimal = render_cfg.get("captions") == "minimal"
        ms = Image.new("L", (1, H))
        for y in range(H): ms.putpixel((0, y), int(255 * min(.5, max(0, (y - 1050) / 700))))
        self.mshade = ms.resize((W, H)); self.clip_frame = None

    # ---------- helpers ----------
    def color(self, name): return self.C.get(name or "", self.accent) if not (name or "").startswith("#") else hexrgb(name)

    def cue(self, i, word, nth=0):
        """Seconds into scene i when `word` is spoken (None/unknown → scene start)."""
        if not word: return 0.0
        hits = [w["start"] for w in self.WORDS[i] if norm(w["word"]).startswith(norm(word))]
        return hits[min(nth, len(hits) - 1)] if hits else 0.0

    def _cover(self, im):
        sc = max(W / im.width, H / im.height) * 1.08
        return im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)

    def _load_clip(self, path):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        return [Image.fromarray(f) for f in fr]

    def pill(self, d, x, y, s, f, col, a=1.0, fill=False):
        w = d.textlength(s, font=f) + 60; h = f.size + 34
        d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], h / 2, fill=A(col, a) if fill else A((8, 20, 36), a * .85), outline=A(col, a), width=4)
        d.text((x, y), s, font=f, fill=A((8, 20, 36) if fill else col, a), anchor="mm")

    # ---------- layers ----------
    def background(self, i, t, gt):
        D = self.durs[i]; gx, gy = W / 2, H / 2
        if i in self.clips and self.clip_frame is not None:
            im = self.clip_frame.copy()
            if self.minimal: im.paste(self.black, (0, 0), self.mshade); return im
        elif i in self.art:
            def view(src, t0):
                tt = t - t0; z = 1.0 + .06 * (tt / D) + .03 * (1 - back(min(1, tt / .35)))
                cw, ch = int(src.width / 1.08 / z), int(src.height / 1.08 / z)
                x0, y0 = (src.width - cw) // 2, (src.height - ch) // 2
                return src.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR)
            L = self.art[i]; k = max(j for j, (_, at) in enumerate(L) if at <= t or j == 0)
            im = view(*L[k])
            if k > 0 and t - L[k][1] < .35: im = Image.blend(view(*L[k - 1]), im, (t - L[k][1]) / .35)
        else:
            im = self.base.copy(); im.paste(self.glow_col, (int(gx - 450 + 30 * math.sin(gt * .5)), int(gy - 450 + 20 * math.cos(gt * .4))), self.glow)
        d = ImageDraw.Draw(im); dim = i in self.art or i in self.clips
        for x, y, r, sp, ph in (self.parts[::3] if dim else self.parts):
            yy = (y - sp * gt) % H; xx = x + 18 * math.sin(gt * .6 + ph); rr = r * (.6 if dim else 1)
            d.ellipse([xx - rr, yy - rr, xx + rr, yy + rr], fill=tuple(int(v * .35) for v in self.accent))
        if dim: im.paste(self.black, (0, 0), self.shade)
        return im

    def overlays(self, d, i, t):
        s = self.scenes[i]; W2 = W / 2
        pills = [o for o in s.get("overlays", []) if o.get("type") == "pill"]
        live = [o for o in pills if t >= self.cue(i, o.get("cue"))]
        if live:   # only the newest pill shows at the top
            o = live[-1]; at = self.cue(i, o.get("cue"))
            self.pill(d, W2, 330, o["text"], BOLD(46), self.color(o.get("color")), seg(t, at, at + .25))
        tags = [o for o in s.get("overlays", []) if o.get("type") == "tag"]
        for j, o in enumerate(tags):
            at = self.cue(i, o.get("cue"))
            if t > at: self.pill(d, W2, 1120 + j * 105 - (len(tags) - 3) * 50 * (len(tags) > 3), o["text"], BOLD(44), self.color(o.get("color")), seg(t, at, at + .2), fill=True)
        for o in s.get("overlays", []):
            ty = o.get("type")
            if ty == "title":
                at = self.cue(i, o.get("cue")); q = pop(t, at)
                if q: d.text((W2, 300), o["text"], font=BLACK(min(135, 1700 / max(4, len(o["text"]))) * (.6 + .4 * q)), fill=A(self.white, q), anchor="mm", stroke_width=10, stroke_fill=A((4, 12, 24), q * .9))
            elif ty == "counter":
                steps = [(self.cue(i, x.get("cue")), x["text"]) for x in o.get("steps", [])]
                cur = [x for x in steps if t >= x[0]]
                if cur:
                    at, txt = cur[-1]; q = pop(t, at, .25)
                    self.pill(d, W2, 1260, txt, BLACK(64 * (.8 + .2 * q)), self.color(o.get("color", "pink")), 1, fill=True)
            elif ty == "pulse":
                at = self.cue(i, o.get("cue")); m = seg(t, at - .05, at + .3); x, y = o.get("x", .5) * W, o.get("y", .5) * H - 70
                for k in range(3):
                    ph = (t * .8 + k / 3) % 1; r = 80 + 240 * ph
                    d.ellipse([x - r, y - r, x + r, y + r], outline=A(self.color(o.get("color")), m * (1 - ph)), width=7)
            elif ty == "list":
                items = o.get("items", []); y0 = 420; shown = [k for k, it in enumerate(items) if t > self.cue(i, it.get("cue"))]
                if shown: d.rounded_rectangle([90, y0 - 75, 990, y0 + 130 * max(shown) + 65], 36, fill=(6, 14, 28, 175))
                for k, it in enumerate(items):
                    at = self.cue(i, it.get("cue")); q = pop(t, at)
                    if not q: continue
                    y = y0 + 130 * k; x = 160 + 60 * (1 - q); mk = it.get("mark", "v")
                    col = {"x": self.color("pink"), "v": self.color("lime")}.get(mk, self.color("sky"))
                    d.ellipse([x - 38, y - 38, x + 38, y + 38], outline=A(col, q), width=5)
                    if mk == "x": d.line([(x - 15, y - 15), (x + 15, y + 15)], fill=A(col, q), width=8); d.line([(x - 15, y + 15), (x + 15, y - 15)], fill=A(col, q), width=8)
                    elif mk == "v": d.line([(x - 17, y), (x - 4, y + 15), (x + 19, y - 15)], fill=A(col, q), width=8)
                    else: d.polygon([(x - 10, y - 15), (x + 15, y), (x - 10, y + 15)], fill=A(col, q))
                    f = BLACK(56) if mk != ">" else BOLD(50)
                    while d.textlength(it["text"], font=f) > 760 and f.size > 34: f = (BLACK if mk != ">" else BOLD)(f.size - 3)
                    d.text((x + 65, y), it["text"], font=f, fill=A(self.white if mk != "x" else (200, 210, 220), q), anchor="lm")
                    if mk == "x" and t > at + .4:
                        d.line([(x + 62, y + 4), (x + 65 + d.textlength(it["text"], font=f) * seg(t, at + .4, at + .7), y + 4)], fill=A(col, .9), width=6)
            elif ty == "end":
                q = pop(t, self.cue(i, o.get("cue"))); d.text((W2, 640), "FOLLOW", font=BOLD(64), fill=A(self.white, q), anchor="mm")
                name = self.brand.get("name", "").upper(); q2 = pop(t, self.cue(i, o.get("cue2") or o.get("cue")) + .2, .35)
                d.text((W2, 820), name, font=BLACK(min(122, 1500 / max(6, len(name))) * (.6 + .4 * q2)), fill=A(self.accent, q2), anchor="mm")
                q3 = seg(t, 1.3, 1.7); d.text((W2, 1010), self.brand.get("tagline", ""), font=BOLD(54), fill=A(self.color("lime"), q3), anchor="mm")

    def captions(self, im, i, t):
        if self.scenes[i].get("no_captions"): return
        d = ImageDraw.Draw(im); words = self.WORDS[i]; wt = [w["start"] for w in words]
        groups, cur = [], []
        for k, w in enumerate(words):
            cur.append(k)
            if len(cur) == 3 or w["word"][-1] in ".,?!:": groups.append(cur); cur = []
        if cur: groups.append(cur)
        g = None
        for gr in groups:
            if wt[gr[0]] <= t: g = gr
        if g is None: return
        s = back(min(1, (t - wt[g[0]]) / .18)); f = BLACK(76 * (.82 + .18 * s))
        toks = [words[k]["word"] for k in g]; gap = d.textlength(" ", font=f)
        lines = [g] if sum(d.textlength(x, font=f) for x in toks) + gap * (len(toks) - 1) < 980 else [g[:2], g[2:]]
        y = 1540 - (len(lines) - 1) * 50
        for line in lines:
            lw = sum(d.textlength(words[k]["word"], font=f) for k in line) + gap * (len(line) - 1); x = (W - lw) / 2
            for k in line:
                w = words[k]["word"]; active = wt[k] <= t and (k + 1 >= len(wt) or wt[k + 1] > t)
                d.text((x, y), w, font=f, fill=self.accent if active else (245, 250, 252), anchor="lm", stroke_width=5, stroke_fill=(4, 10, 20))
                x += d.textlength(w, font=f) + gap
            y += 100

    def chrome(self, im, gt):
        d = ImageDraw.Draw(im); a = self.accent; name = self.brand.get("name", "").upper(); f = BOLD(40)
        w = d.textlength(name, font=f) + 70
        d.rounded_rectangle([60, 104, 60 + w, 172], 34, outline=a, width=4); d.text((60 + w / 2, 138), name, font=f, fill=a, anchor="mm")
        d.rounded_rectangle([60, 56, W - 60, 66], 5, fill=(30, 50, 66)); d.rounded_rectangle([60, 56, 60 + (W - 120) * gt / self.total, 66], 5, fill=a)
        d.text((W / 2, 1880), "AI voice and animation", font=SEMI(26), fill=(110, 130, 150), anchor="mm")

    def captions_minimal(self, im, i, t):
        """One word at a time, small white sans-serif with a soft shadow, lower-middle of the frame."""
        if self.scenes[i].get("no_captions"): return
        words = self.WORDS[i]; cur = None
        for w in words:
            if w["start"] <= t: cur = w
        if cur is None or t > cur["end"] + 0.25: return
        d = ImageDraw.Draw(im); f = SEMI(64); txt = cur["word"].strip(".,;:!?\"")
        for ox, oy, a in ((0, 4, 150), (0, 2, 200), (2, 2, 120)): d.text((W / 2 + ox, 1330 + oy), txt, font=f, fill=(0, 0, 0), anchor="mm")
        d.text((W / 2, 1330), txt, font=f, fill=(255, 255, 255), anchor="mm")

    def chrome_minimal(self, im, gt):
        d = ImageDraw.Draw(im); name = self.brand.get("name", "").upper()
        d.text((64, 110), name, font=BOLD(30), fill=self.accent, anchor="lm", stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((W / 2, 1880), "AI voice", font=SEMI(24), fill=(200, 205, 210), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))

    def frame(self, i, t):
        D = self.durs[i]; gt = self.starts[i] + t
        im = self.background(i, t, gt)
        if self.minimal and (i in self.clips or self.scenes[i].get("no_captions")):
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); self.overlays(ImageDraw.Draw(layer), i, t)
            im.paste(layer, (0, 0), layer); self.chrome_minimal(im, gt); self.captions_minimal(im, i, t)
            if i == 0 and t < .15: im = Image.blend(Image.new("RGB", (W, H)), im, t / .15)
            return im
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); self.overlays(ImageDraw.Draw(layer), i, t)
        z = 1.10 - .10 * back(min(1, t / .35)) + .035 * (t / D)
        shake = 9 * max(0, 1 - t / .25) * math.sin(t * 90) if i == 0 else 0
        lw, lh = int(W * z), int(H * z); lay = layer.resize((lw, lh), Image.BILINEAR)
        im.paste(lay, ((W - lw) // 2 + int(shake), (H - lh) // 2 + 70), lay)
        if t < .08 and i > 0: im = Image.blend(im, Image.new("RGB", (W, H), (230, 255, 250)), .35 * (1 - t / .08))
        self.chrome(im, gt); self.captions(im, i, t)
        if i == 0 and t < .2: im = Image.blend(Image.new("RGB", (W, H)), im, t / .2)
        return im

    # ---------- output ----------
    def render_scene(self, i):
        tmp, out = f"{self.f}/scene_{i}.tmp.mp4", f"{self.f}/scene_{i}.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(self.FPS), "-i", "-",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        dec = None
        if i in self.clips:
            dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-stream_loop", "-1", "-i", self.clips[i], "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={self.FPS}",
                                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        for k in range(int(round(self.durs[i] * self.FPS))):
            if dec:
                buf = dec.stdout.read(W * H * 3)
                if len(buf) == W * H * 3: self.clip_frame = Image.frombuffer("RGB", (W, H), buf, "raw", "RGB", 0, 1)
            p.stdin.write(self.frame(i, k / self.FPS).tobytes())
        if dec: dec.kill(); self.clip_frame = None
        p.stdin.close()
        if p.wait() != 0: raise SystemExit(f"scene {i} failed to encode")
        os.replace(tmp, out)

    def audio(self):
        SR = 24000; n = int(self.total * SR) + SR; rng = np.random.default_rng(3)
        music = np.pad(self.music.make(self.total, SR), (0, n))[:n]; sfx = np.zeros(n)
        def add(at, sig): s0 = max(0, int(at * SR)); sfx[s0:s0 + len(sig)] += sig[:max(0, n - s0)]
        def snd(kind):
            if kind == "whoosh":
                L = int(.45 * SR); x = np.arange(L) / SR; return .5 * np.convolve(rng.standard_normal(L), np.ones(12) / 12, "same") * np.sin(np.pi * x / .45) ** 2
            if kind == "ding":
                x = np.arange(int(1.2 * SR)) / SR; return .35 * (np.sin(2 * np.pi * 1318 * x) + .5 * np.sin(2 * np.pi * 1975 * x)) * np.exp(-x * 4)
            if kind == "thud":
                x = np.arange(int(.4 * SR)) / SR; return .9 * np.sin(2 * np.pi * (40 + 90 * np.exp(-x * 25)) * x) * np.exp(-x * 9)
            f = float(kind.split(":")[1]) if ":" in kind else 880
            x = np.arange(int(.12 * SR)) / SR; return .5 * np.sin(2 * np.pi * f * x * (1 + 2 * np.exp(-x * 40))) * np.exp(-x * 35)
        if self.rc.get("sfx", True):
            for i, st in enumerate(self.starts):
                if i: add(st - .15, snd("whoosh"))
                for e in self.scenes[i].get("sfx", []): add(st + self.cue(i, e.get("cue")), snd(e.get("kind", "pop")))
        parts = []
        for i in range(len(self.durs)):
            v, sr = sf.read(f"{self.f}/vo_{i}.wav")
            if sr != SR: v = np.interp(np.linspace(0, len(v) - 1, int(len(v) * SR / sr)), np.arange(len(v)), v)
            parts.append(np.pad(v, (0, max(0, int(self.durs[i] * SR) - len(v))))[:int(self.durs[i] * SR)])
        voice = np.pad(np.concatenate(parts), (0, n))[:n]
        venv = np.convolve(np.abs(voice), np.ones(2400) / 2400, "same"); duck = 1 - .55 * np.minimum(1, venv / (venv.max() * .3 + 1e-9))
        t = np.arange(n) / SR; mix = (voice + music * duck + sfx * .35) * np.clip((self.total - t) / 1.0, 0, 1)
        mix = mix[:int(self.total * SR)]; sf.write(f"{self.f}/mix.wav", mix / (np.abs(mix).max() + 1e-9) * .9, SR)

    def build(self, out):
        out = os.path.abspath(out)
        for i in range(len(self.durs)): self.render_scene(i)
        self.audio()
        open(f"{self.f}/list.txt", "w").write("".join(f"file 'scene_{i}.mp4'\n" for i in range(len(self.durs))))
        lufs = self.rc.get("loudness", -14)
        subprocess.run(f"cd '{self.f}' && ffmpeg -y -loglevel error -f concat -safe 0 -i list.txt -c copy video.mp4 && "
                       f"ffmpeg -y -loglevel error -i video.mp4 -i mix.wav -map 0:v -map 1:a -c:v copy -af loudnorm=I={lufs}:TP=-1.5:LRA=11 -ar 48000 "
                       f"-c:a aac -b:a 192k -shortest -movflags +faststart out.tmp.mp4 && mv out.tmp.mp4 '{out}'", shell=True, check=True)
        return self.total


def loudness(path):
    r = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    return float(m[-1]) if m else None
