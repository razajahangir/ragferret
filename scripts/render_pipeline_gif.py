"""Render docs/pipeline.gif, the animated ingest + search diagram in the README.

    python scripts/render_pipeline_gif.py

Needs Pillow and ffmpeg (for a dithered 256-colour palette). Frames are drawn
at 2x and downsampled, so edges and text stay smooth.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "pipeline.gif"

W, H = 1200, 520
S = 2  # supersampling
FPS = 25

# Palette
BG_TOP = (9, 13, 26)
BG_BOT = (13, 17, 34)
GRID = (255, 255, 255, 10)
NODE_FILL = (20, 26, 45)
NODE_FILL_LIT = (22, 34, 52)
NODE_BORDER = (40, 49, 76)
TEXT = (232, 236, 246)
TEXT_DIM = (150, 160, 186)
SUB = (110, 122, 152)
EDGE = (44, 53, 82)
TEAL = (45, 212, 191)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)

FONT_DIR = Path("/usr/share/fonts/truetype")


def font(name: str, size: float) -> ImageFont.FreeTypeFont:
    paths = {
        "bold": FONT_DIR / "lato/Lato-Bold.ttf",
        "semi": FONT_DIR / "lato/Lato-Semibold.ttf",
        "medium": FONT_DIR / "lato/Lato-Medium.ttf",
        "regular": FONT_DIR / "lato/Lato-Regular.ttf",
        "mono": FONT_DIR / "noto/NotoSansMono-Regular.ttf",
        "monob": FONT_DIR / "noto/NotoSansMono-Bold.ttf",
    }
    return ImageFont.truetype(str(paths[name]), int(size * S))


F_TITLE = font("bold", 22)
F_KICKER = font("monob", 11)
F_NODE = font("semi", 16)
F_SUB = font("mono", 11)
F_LANE = font("monob", 11)
F_FOOT = font("mono", 11)


def s(v: float) -> int:
    return int(round(v * S))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- layout

class Node:
    def __init__(self, key, x, y, w, h, title, sub, color=TEAL, dashed=False, accent=False):
        self.key, self.x, self.y, self.w, self.h = key, x, y, w, h
        self.title, self.sub, self.color = title, sub, color
        self.dashed, self.accent = dashed, accent

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def left(self):
        return (self.x, self.cy)

    @property
    def right(self):
        return (self.x + self.w, self.cy)


PAD = 56
ING_Y, ING_H = 150, 66
ING_W = 182
ing_gap = (W - 2 * PAD - 5 * ING_W) / 4
ingest = [
    Node("upload", 0, ING_Y, ING_W, ING_H, "Upload", "pdf · docx · md · txt"),
    Node("parse", 0, ING_Y, ING_W, ING_H, "Parse", "sections + headings"),
    Node("chunk", 0, ING_Y, ING_W, ING_H, "Chunk", "300 tok · 30% overlap"),
    Node("embed", 0, ING_Y, ING_W, ING_H, "Embed", "BGE-M3 · ONNX CPU"),
    Node("store", 0, ING_Y, ING_W, ING_H, "PostgreSQL", "pgvector + tsvector"),
]
for i, n in enumerate(ingest):
    n.x = PAD + i * (ING_W + ing_gap)

SR_CY = 372
SR_H = 66
q = Node("query", PAD, SR_CY - SR_H / 2, 132, SR_H, "Query", "a question")
eq = Node("equery", 0, SR_CY - SR_H / 2, 142, SR_H, "Embed query", "same model")
vec = Node("vector", 0, SR_CY - 40 - 27, 168, 54, "Vector search", "HNSW · cosine", color=TEAL)
kw = Node("keyword", 0, SR_CY + 40 - 27, 168, 54, "Keyword search", "ts_rank_cd · GIN", color=VIOLET)
rrf = Node("rrf", 0, SR_CY - SR_H / 2, 146, SR_H, "RRF fusion", "Σ 1 / (k + rank)")
rr = Node("rerank", 0, SR_CY - SR_H / 2, 122, SR_H, "Rerank", "optional", dashed=True)
top = Node("top", 0, SR_CY - SR_H / 2, 132, SR_H, "top_k", "passages", accent=True)

_widths = q.w + eq.w + vec.w + rrf.w + rr.w + top.w
_gap = (W - 2 * PAD - _widths) / 6  # the two fork/merge gaps count double
eq.x = q.x + q.w + _gap
vec.x = kw.x = eq.x + eq.w + 1.5 * _gap
rrf.x = vec.x + vec.w + 1.5 * _gap
rr.x = rrf.x + rrf.w + _gap
top.x = rr.x + rr.w + _gap

search = [q, eq, vec, kw, rrf, rr, top]
ALL = ingest + search


def bezier(p0, p1, p2, p3, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def straight(a, b, gap=10):
    return [(a[0] + gap, a[1]), (b[0] - gap, b[1])]


def curve(a, b, gap=10):
    a = (a[0] + gap, a[1])
    b = (b[0] - gap, b[1])
    dx = (b[0] - a[0]) * 0.55
    return bezier(a, (a[0] + dx, a[1]), (b[0] - dx, b[1]), b)


class Edge:
    def __init__(self, pts, color, start, dur):
        self.pts, self.color, self.start, self.dur = pts, color, start, dur
        self.lens = [0.0]
        for p, q_ in zip(pts, pts[1:]):
            self.lens.append(self.lens[-1] + math.dist(p, q_))

    def at(self, frac):
        L = self.lens[-1] * clamp(frac)
        for i in range(1, len(self.lens)):
            if self.lens[i] >= L:
                seg = self.lens[i] - self.lens[i - 1] or 1
                t = (L - self.lens[i - 1]) / seg
                a, b = self.pts[i - 1], self.pts[i]
                return (lerp(a[0], b[0], t), lerp(a[1], b[1], t))
        return self.pts[-1]

    def upto(self, frac):
        L = self.lens[-1] * clamp(frac)
        out = [self.pts[0]]
        for i in range(1, len(self.pts)):
            if self.lens[i] <= L:
                out.append(self.pts[i])
            else:
                out.append(self.at(frac))
                break
        return out

    def progress(self, t):
        return ease((t - self.start) / self.dur)


# ---------------------------------------------------------------- timeline (frames)

E = 9  # frames per edge
arrive: dict[str, float] = {}
edges: list[Edge] = []

t = 4
arrive["upload"] = t
for a, b in zip(ingest, ingest[1:]):
    edges.append(Edge(straight(a.right, b.left), TEAL, t, E))
    t += E
    arrive[b.key] = t

t += 8
arrive["query"] = t
edges.append(Edge(straight(q.right, eq.left), TEAL, t, E))
t += E
arrive["equery"] = t
edges.append(Edge(curve(eq.right, vec.left), TEAL, t, E + 2))
edges.append(Edge(curve(eq.right, kw.left), VIOLET, t, E + 2))
t += E + 2
arrive["vector"] = arrive["keyword"] = t
edges.append(Edge(curve(vec.right, rrf.left), TEAL, t, E + 2))
edges.append(Edge(curve(kw.right, rrf.left), VIOLET, t, E + 2))
t += E + 2
arrive["rrf"] = t
edges.append(Edge(straight(rrf.right, rr.left), TEAL, t, E))
t += E
arrive["rerank"] = t
edges.append(Edge(straight(rr.right, top.left), TEAL, t, E))
t += E
arrive["top"] = t
HOLD_END = t + 40
FADE = 10
TOTAL = HOLD_END + FADE


def fade_factor(t):
    if t < HOLD_END:
        return 1.0
    return 1 - ease((t - HOLD_END) / FADE)


# ---------------------------------------------------------------- static background

def make_background() -> Image.Image:
    bg = Image.new("RGBA", (s(W), s(H)))
    px = ImageDraw.Draw(bg)
    for y in range(s(H)):
        px.line([(0, y), (s(W), y)], fill=mix(BG_TOP, BG_BOT, y / s(H)) + (255,))

    # soft colour washes
    wash = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    wd = ImageDraw.Draw(wash)
    wd.ellipse([s(-200), s(-260), s(520), s(260)], fill=TEAL + (34,))
    wd.ellipse([s(760), s(300), s(1420), s(780)], fill=VIOLET + (34,))
    wash = wash.filter(ImageFilter.GaussianBlur(s(120)))
    bg.alpha_composite(wash)

    # dot grid
    grid = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid)
    step = 24
    for gx in range(step // 2, W, step):
        for gy in range(step // 2, H, step):
            r = 0.9 * S
            gd.ellipse([s(gx) - r, s(gy) - r, s(gx) + r, s(gy) + r], fill=GRID)
    bg.alpha_composite(grid)

    d = ImageDraw.Draw(bg)
    # header
    d.text((s(PAD), s(44)), "RETRIEVAL PIPELINE", font=F_KICKER, fill=TEAL, anchor="ls")
    d.text((s(PAD), s(78)), "Ingest once. Retrieve the right passage.", font=F_TITLE, fill=TEXT, anchor="ls")

    # legend, right aligned
    lx = s(W - PAD)
    items = [("keyword", VIOLET), ("vector", TEAL)]
    for label, col in items:
        tw = d.textlength(label, font=F_SUB)
        d.text((lx, s(72)), label, font=F_SUB, fill=TEXT_DIM, anchor="rs")
        cx = lx - tw - s(10)
        d.ellipse([cx - s(4), s(68) - s(4) - s(0.5), cx + s(4), s(68) + s(4) - s(0.5)], fill=col)
        lx = cx - s(22)

    # lane labels + rules
    def lane(y, num, label):
        d.text((s(PAD), s(y)), num, font=F_LANE, fill=TEAL, anchor="ls")
        nw = d.textlength(num + "  ", font=F_LANE)
        d.text((s(PAD) + nw, s(y)), label, font=F_LANE, fill=TEXT_DIM, anchor="ls")
        lw = d.textlength(num + "  " + label, font=F_LANE)
        d.line([(s(PAD) + lw + s(14), s(y - 4)), (s(W - PAD), s(y - 4))], fill=(255, 255, 255, 18), width=S)

    lane(130, "01", "INGEST")
    lane(296, "02", "SEARCH")

    # footer
    d.line([(s(PAD), s(470)), (s(W - PAD), s(470))], fill=(255, 255, 255, 18), width=S)
    foot = "No GPU  ·  no LangChain  ·  one container  ·  per-collection HNSW  ·  GIN full-text index"
    d.text((s(PAD), s(496)), foot, font=F_FOOT, fill=SUB, anchor="ls")
    d.text((s(W - PAD), s(496)), "ragferret", font=F_KICKER, fill=TEXT_DIM, anchor="rs")

    # base edges
    for e in edges:
        draw_edge_line(d, e.pts, EDGE, 2)
        draw_arrow(d, e.pts, EDGE)
    return bg


def draw_edge_line(d, pts, color, width):
    d.line([(s(x), s(y)) for x, y in pts], fill=color, width=s(width), joint="curve")


def draw_arrow(d, pts, color, size=6):
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    tip = (s(x2 + 2 * math.cos(ang)), s(y2 + 2 * math.sin(ang)))
    l = (s(x2 - size * math.cos(ang - 0.5)), s(y2 - size * math.sin(ang - 0.5)))
    r = (s(x2 - size * math.cos(ang + 0.5)), s(y2 - size * math.sin(ang + 0.5)))
    d.polygon([tip, l, r], fill=color)


def gradient_rect(w, h, c1, c2):
    g = Image.new("RGBA", (w, h))
    gd = ImageDraw.Draw(g)
    for x in range(w):
        gd.line([(x, 0), (x, h)], fill=mix(c1, c2, x / max(1, w - 1)) + (255,))
    return g


def dashed_round_rect(d, box, radius, color, width, dash=7, gapl=5):
    x0, y0, x1, y1 = box
    # straight edges only; corners drawn as arcs
    r = radius
    segs = [((x0 + r, y0), (x1 - r, y0)), ((x1, y0 + r), (x1, y1 - r)),
            ((x1 - r, y1), (x0 + r, y1)), ((x0, y1 - r), (x0, y0 + r))]
    for (ax, ay), (bx, by) in segs:
        L = math.dist((ax, ay), (bx, by))
        n = int(L // s(dash + gapl))
        for i in range(n + 1):
            t0 = i * s(dash + gapl) / L
            t1 = min(1, t0 + s(dash) / L)
            if t0 >= 1:
                break
            d.line([(lerp(ax, bx, t0), lerp(ay, by, t0)), (lerp(ax, bx, t1), lerp(ay, by, t1))],
                   fill=color, width=width)
    for cx, cy, st in [(x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)]:
        d.arc([cx - r, cy - r, cx + r, cy + r], st, st + 90, fill=color, width=width)


# ---------------------------------------------------------------- frames

def node_level(n: Node, t: float) -> float:
    a = arrive[n.key]
    return ease((t - a) / 4) * fade_factor(t)


def render(t: float, bg: Image.Image) -> Image.Image:
    im = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    glow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(im)
    ff = fade_factor(t)

    # lit edges + packets
    packets = []
    for e in edges:
        p = e.progress(t)
        if p <= 0:
            continue
        col = mix(EDGE, e.color, ff * 0.85)
        pts = e.upto(p)
        if len(pts) >= 2:
            draw_edge_line(d, pts, col, 2)
            draw_edge_line(gd, pts, e.color + (int(70 * ff),), 4)
        if p >= 1:
            draw_arrow(d, e.pts, col)
        if 0 < p < 1:
            packets.append((e.at(p), e.color, e.at(max(0, p - 0.18))))

    # nodes
    for n in ALL:
        lv = node_level(n, t)
        box = [s(n.x), s(n.y), s(n.x + n.w), s(n.y + n.h)]
        rad = s(12)
        if n.accent and lv > 0:
            # glow behind
            gd.rounded_rectangle(box, rad, fill=TEAL + (int(150 * lv),))
            grad = gradient_rect(box[2] - box[0], box[3] - box[1], mix(NODE_FILL, (20, 184, 166), lv),
                                 mix(NODE_FILL, (124, 92, 236), lv))
            mask = Image.new("L", grad.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, grad.size[0] - 1, grad.size[1] - 1], rad, fill=255)
            im.paste(grad, (box[0], box[1]), mask)
            d.rounded_rectangle(box, rad, outline=mix(NODE_BORDER, (190, 240, 235), lv), width=S)
        else:
            fill = mix(NODE_FILL, NODE_FILL_LIT, lv)
            border = mix(NODE_BORDER, n.color, lv)
            if lv > 0:
                gd.rounded_rectangle(box, rad, outline=n.color + (int(170 * lv),), width=s(3))
            d.rounded_rectangle(box, rad, fill=fill)
            if n.dashed:
                dashed_round_rect(d, box, rad, border, S)
            else:
                d.rounded_rectangle(box, rad, outline=border, width=S)
            # status dot
            dx, dy = box[0] + s(14), box[1] + s(14)
            d.ellipse([dx - s(3), dy - s(3), dx + s(3), dy + s(3)], fill=mix((52, 62, 92), n.color, lv))

        title_col = mix(TEXT_DIM, (255, 255, 255), lv) if not n.accent else mix(TEXT_DIM, (255, 255, 255), lv)
        sub_col = mix(SUB, (205, 245, 240) if n.accent else TEXT_DIM, lv)
        cx = s(n.x + n.w / 2)
        d.text((cx, s(n.cy - 8)), n.title, font=F_NODE, fill=title_col, anchor="mm")
        d.text((cx, s(n.cy + 13)), n.sub, font=F_SUB, fill=sub_col, anchor="mm")

    # top_k pulse ring
    a = arrive["top"]
    for k in range(2):
        pt = (t - a - k * 7) / 16
        if 0 <= pt <= 1:
            grow = 14 * ease(pt)
            alpha = int(170 * (1 - pt))
            box = [s(top.x - grow), s(top.y - grow), s(top.x + top.w + grow), s(top.y + top.h + grow)]
            d.rounded_rectangle(box, s(12 + grow), outline=TEAL + (alpha,), width=S)

    # packets (on top)
    for (x, y), col, (tx, ty) in packets:
        gd.ellipse([s(x - 12), s(y - 12), s(x + 12), s(y + 12)], fill=col + (200,))
        d.line([(s(tx), s(ty)), (s(x), s(y))], fill=col, width=s(3))
        d.ellipse([s(x - 5), s(y - 5), s(x + 5), s(y + 5)], fill=(255, 255, 255))
        d.ellipse([s(x - 5), s(y - 5), s(x + 5), s(y + 5)], outline=col, width=S)

    glow = glow.filter(ImageFilter.GaussianBlur(s(8)))
    out = Image.alpha_composite(bg, glow)
    out = Image.alpha_composite(out, im)
    return out.resize((W, H), Image.LANCZOS).convert("RGB")


def main() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required")
    bg = make_background()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(TOTAL):
            frame = render(i, bg)
            frame.save(tmp / f"f{i:04d}.png")
        palette = tmp / "palette.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"),
                        "-vf", "palettegen=max_colors=256:stats_mode=full", str(palette)], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"),
                        "-i", str(palette), "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                        "-loop", "0", str(OUT)], check=True)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {TOTAL} frames)")


if __name__ == "__main__":
    main()
