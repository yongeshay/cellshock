"""A flat-vector viper drawn in code: coiled body with shading and diamond pattern, triangular head, slit-pupil eye,
jaw that opens to show fangs. strike p: 0 = coiled and raised, 1 = fully lunged with mouth open."""
import math
from PIL import Image, ImageDraw

def _bez(p0, p1, p2, p3, u):
    a = (1 - u) ** 3; b = 3 * (1 - u) ** 2 * u; c = 3 * (1 - u) * u * u; d = u ** 3
    return (a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1])

def _mix(c1, c2, k): return tuple(int(c1[i] + (c2[i] - c1[i]) * k) for i in range(3))
def _lerp(a, b, k): return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)

def centerline(p, sway=0.0, n=220):
    pts = []
    cx, cy = 430, 770
    for j in range(int(n * .58)):
        s = j / (n * .58); th = math.pi * .35 + s * math.pi * 2.25; r = 250 - 135 * s
        pts.append((cx + r * math.cos(th), cy + r * .42 * math.sin(th)))
    P0 = pts[-1]
    rest = dict(H=(560 + 18 * sway, 330 + 10 * math.sin(sway * 2)), c1=(P0[0] - 200, P0[1] - 150), c2=(380, 380))
    hit = dict(H=(900, 470), c1=(P0[0] + 40, P0[1] - 300), c2=(640, 330))
    H = _lerp(rest["H"], hit["H"], p); c1 = _lerp(rest["c1"], hit["c1"], p); c2 = _lerp(rest["c2"], hit["c2"], p)
    m = n - len(pts)
    for j in range(1, m + 1): pts.append(_bez(P0, c1, c2, H, j / m))
    return pts

def radius(s):
    if s < .18: return 8 + (58 - 8) * (s / .18) ** .8
    if s < .6: return 58 + 6 * math.sin((s - .18) / .42 * math.pi)
    return 58 - 16 * (s - .6) / .4

def draw_snake(size, p=0.0, sway=0.0, body=(13, 148, 136), dark=None, belly=None, mouth=(220, 38, 38), ink=(15, 23, 42), ss=2):
    """Returns an RGBA image size x size. Drawn on a 1000-unit canvas, supersampled."""
    dark = dark or _mix(body, ink, .45); belly = belly or _mix(body, (255, 255, 255), .45)
    S = 1000 * ss; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    pts = centerline(p, sway); n = len(pts); k = ss
    # ground shadow under the coil
    d.ellipse([170 * k, 860 * k, 700 * k, 930 * k], fill=(0, 0, 0, 38))
    # body: shadow, main, highlight
    for j, (x, y) in enumerate(pts):
        r = radius(j / n) * k; x *= k; y *= k
        d.ellipse([x - r + .10 * r, y - r + .16 * r, x + r + .10 * r, y + r + .16 * r], fill=dark + (255,))
        d.ellipse([x - r, y - r, x + r, y + r], fill=body + (255,))
    for j, (x, y) in enumerate(pts):
        r = radius(j / n) * k; x *= k; y *= k
        d.ellipse([x - r * .55 - r * .25, y - r * .55 - r * .32, x + r * .55 - r * .25, y + r * .55 - r * .32], fill=_mix(body, (255, 255, 255), .18) + (255,))
    # diamond pattern along the back
    for j in range(6, n - 10, 9):
        x, y = pts[j]; x2, y2 = pts[j + 1]; a = math.atan2(y2 - y, x2 - x); r = radius(j / n) * .62 * k; x *= k; y *= k
        ca, sa = math.cos(a), math.sin(a)
        dia = [(x + ca * r, y + sa * r), (x - sa * r * .55, y + ca * r * .55), (x - ca * r, y - sa * r), (x + sa * r * .55, y - ca * r * .55)]
        d.polygon(dia, fill=dark + (255,))
        rr = r * .35; d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=belly + (255,))
    # head
    hx, hy = pts[-1]; px, py = pts[-6]; ang = math.atan2(hy - py, hx - px)
    jaw = math.radians(42) * min(1, p * 1.4)
    HS = 1.4
    def T(lx, ly, rot):
        lx, ly = lx * HS, ly * HS; c, s_ = math.cos(ang + rot), math.sin(ang + rot); return ((hx + lx * c - ly * s_) * k, (hy + lx * s_ + ly * c) * k)
    hinge = (-36, 4)
    def J(lx, ly, rot):   # rotate around the hinge
        c, s_ = math.cos(rot), math.sin(rot); dx, dy = lx - hinge[0], ly - hinge[1]
        return T(hinge[0] + dx * c - dy * s_, hinge[1] + dx * s_ + dy * c, 0)
    up, lo = -jaw * .55, jaw * .45
    if jaw > .05:
        d.polygon([J(-30, 0, 0), J(92, -6, up), J(80, 14, lo)], fill=mouth + (255,))
        d.polygon([J(-20, 4, 0), J(70, 0, up), J(64, 10, lo)], fill=_mix(mouth, ink, .35) + (255,))
    lower = [J(-58, 8, lo), J(-20, 30, lo), J(40, 26, lo), J(84, 12, lo), J(86, 4, lo), J(-40, 2, lo)]
    d.polygon(lower, fill=_mix(body, ink, .2) + (255,))
    upper = [J(-62, 6, up), J(-54, -40, up), J(-6, -58, up), J(52, -42, up), J(96, -12, up), J(98, 0, up), J(-40, 4, up)]
    d.polygon(upper, fill=body + (255,))
    d.polygon([J(-50, -36, up), J(-6, -54, up), J(48, -40, up), J(10, -34, up)], fill=dark + (255,))   # brow ridge
    if jaw > .12:   # fangs
        for fx in (74, 58):
            d.polygon([J(fx - 6, -2, up), J(fx + 6, -2, up), J(fx - 2, 30, up)], fill=(255, 255, 255, 255))
    ex, ey = J(26, -24, up); er = 15 * k * HS
    d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(250, 204, 21, 255))
    d.ellipse([ex - er * .28, ey - er * .9, ex + er * .28, ey + er * .9], fill=ink + (255,))
    nx, ny = J(84, -14, up); d.ellipse([nx - 4 * k, ny - 4 * k, nx + 4 * k, ny + 4 * k], fill=ink + (255,))
    if p < .08:   # forked tongue flick while resting
        flick = .5 + .5 * math.sin(sway * 9)
        if flick > .45:
            a0 = J(96, 2, up); L = 60 * flick
            tip = (a0[0] + math.cos(ang) * L * k, a0[1] + math.sin(ang) * L * k)
            d.line([a0, tip], fill=mouth + (255,), width=int(6 * k))
            for side in (-1, 1):
                d.line([tip, (tip[0] + math.cos(ang + side * .5) * 18 * k, tip[1] + math.sin(ang + side * .5) * 18 * k)], fill=mouth + (255,), width=int(5 * k))
    return im.resize((size, size), Image.LANCZOS)

if __name__ == "__main__":
    row = Image.new("RGBA", (1600, 400), (244, 246, 250, 255))
    for c, p in enumerate([0, .35, .7, 1.0]):
        row.alpha_composite(draw_snake(400, p, sway=c), (c * 400, 0))
    row.convert("RGB").save("/tmp/snake_test.png")
