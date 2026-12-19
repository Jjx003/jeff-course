"""Chapter 2: pooling.

ch02_pool_numbers: 2x2 max and average pooling on a 4x4 map, by hand.
ch02_pool_shift:   how pooling buys tolerance to small shifts. Glyph images are
    rendered from fonts (synthetic stand-ins for real photos); the feature map
    is ReLU of a vertical-edge filter; the curves are cosine similarities
    between the pooled maps of an image and of its shifted copy, averaged over
    ten glyphs and over every alignment of the image with the pooling grid.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="AF601A")

# ------------------------------------------------------------ numbers
A = np.array([[1, 3, 2, 1],
              [4, 6, 0, 1],
              [3, 1, 1, 0],
              [0, 2, 5, 3]], float)
mx = A.reshape(2, 2, 2, 2).max(axis=(1, 3))
av = A.reshape(2, 2, 2, 2).mean(axis=(1, 3))
cols = [[lm.BLUE, lm.GREEN], [lm.PURPLE, lm.GOLD]]

fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 1.95))
ax.set_aspect("equal"); ax.axis("off")


def cell(x, y, txt, fc, ec, bold=False, lw=0.6):
    ax.add_patch(Rectangle((x, y), 1, 1, fc=fc, ec=ec, lw=lw))
    ax.text(x + .5, y + .5, txt, ha="center", va="center", fontsize=9,
            fontweight="bold" if bold else "normal", color=lm.INK)


for r in range(4):
    for c in range(4):
        col = cols[r // 2][c // 2]
        isMax = A[r, c] == mx[r // 2, c // 2]
        cell(c, 3 - r, f"{A[r, c]:g}", col + "30", "white", lw=1.2)
        if isMax:
            ax.add_patch(Rectangle((c + .06, 3 - r + .06), .88, .88, fc="none", ec=col, lw=1.4))
for k in (0, 2, 4):
    ax.plot([k, k], [0, 4], color="white", lw=3)
    ax.plot([0, 4], [k, k], color="white", lw=3)
ax.text(2, 4.25, "feature map ($4\\times4$)", ha="center", fontsize=8)

for (x0, y0, M, name, fmt) in [(7.2, 2.4, mx, "max pool $2\\times2$, stride 2", "{:g}"),
                               (7.2, -0.6, av, "average pool $2\\times2$, stride 2", "{:g}")]:
    for r in range(2):
        for c in range(2):
            col = cols[r][c]
            cell(x0 + c, y0 + 1 - r, fmt.format(M[r, c]), col + "30", col, lw=0.9)
    ax.text(x0 + 2.3, y0 + 1, name, ha="left", va="center", fontsize=8)
    ax.add_patch(FancyArrowPatch((4.3, 2), (x0 - 0.25, y0 + 1), arrowstyle="-|>",
                                 mutation_scale=9, color="#888888", lw=0.9,
                                 connectionstyle="arc3,rad=%s" % (-0.15 if y0 > 1 else 0.15)))
ax.set_xlim(-0.1, 14.2); ax.set_ylim(-0.75, 4.6)
lm.save(fig, __file__, "ch02_pool_numbers")

# ------------------------------------------------------------ shift tolerance
FONTS = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "TeX Gyre Pagella",
         "TeX Gyre Heros", "TeX Gyre Schola"]


def glyph(ch, font, S=40):
    px = S * 3
    f = Figure(figsize=(1, 1), dpi=px)
    cv = FigureCanvasAgg(f)
    f.patch.set_facecolor("black")
    f.text(0.5, 0.5, ch, color="white", fontsize=62, family=font,
           ha="center", va="center", weight="bold")
    cv.draw()
    a = np.asarray(cv.buffer_rgba())[:, :, 0].astype(float) / 255
    return a.reshape(S, 3, S, 3).mean(axis=(1, 3))


SOB = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4.0


def feat(x):
    H = x.shape[0] - 2
    out = np.zeros((H, H))
    for u in range(3):
        for v in range(3):
            out += SOB[u, v] * x[u:u + H, v:v + H]
    return np.maximum(out, 0)


def place(g, dx, C=64, oy=12, ox=8):
    canvas = np.zeros((C, C))
    canvas[oy:oy + g.shape[0], ox + dx:ox + dx + g.shape[1]] = g
    return canvas


def pool(f, p):
    H = (f.shape[0] // p) * p
    f = f[:H, :H]
    return f.reshape(H // p, p, H // p, p).max(axis=(1, 3))


def cos(a, b):
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


glyphs = [glyph(d, FONTS[i % len(FONTS)]) for i, d in enumerate("0123456789")]
shifts = np.arange(0, 9)
pools = [1, 2, 4, 8]
curves = {}
for p in pools:
    sims = np.zeros(len(shifts))
    n = 0
    for g in glyphs:
        for off in range(8):           # every alignment with the pooling grid
            base = pool(feat(place(g, off)), p)
            for k, s in enumerate(shifts):
                sims[k] += cos(base, pool(feat(place(g, off + s)), p))
            n += 1
    curves[p] = sims / n
    print(p, np.round(curves[p], 3))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
g = glyphs[7]
fm = LinearSegmentedColormap.from_list("fm", ["#FFFFFF", lm.ACCENT])
ink = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#2B2B2B"])
w, h = 0.105, 0.36
for row, s in enumerate([0, 3]):
    y = 0.53 - row * 0.47
    im = place(g, s)[9:57, 5:53]
    F = feat(place(g, s))
    P4 = pool(F, 4)[2:14, 1:13]
    F = F[8:56, 4:52]
    for col, (arr, cmap, ttl) in enumerate([(im, ink, "image"),
                                             (F, fm, "feature map"),
                                             (P4, fm, "max pool $4\\times4$")]):
        a = fig.add_axes([0.035 + col * 0.125, y, w, h])
        a.imshow(arr, cmap=cmap, interpolation="nearest", vmin=0, vmax=arr.max())
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
        if row == 0:
            a.set_title(ttl, fontsize=7.5)
    fig.text(0.02, y + h / 2, "original" if s == 0 else "shifted 3 px", rotation=90,
             ha="center", va="center", fontsize=7.5)

ax = fig.add_axes([0.495, 0.17, 0.48, 0.76])
colors = {1: lm.GRAY, 2: lm.BLUE, 4: lm.ACCENT, 8: lm.PURPLE}
labels = {1: "no pooling", 2: "max pool 2", 4: "max pool 4", 8: "max pool 8"}
for p in pools:
    ax.plot(shifts, curves[p], "-o", color=colors[p], ms=3, lw=1.6)
    ax.text(shifts[-1] + 0.2, curves[p][-1] + {1: -0.035, 2: 0.03, 4: 0, 8: 0}[p], labels[p], color=colors[p],
            fontsize=7.5, va="center")
ax.set_xlim(0, 10.6)
ax.set_ylim(0, 1.03)
ax.set_xticks(shifts)
ax.set_xlabel("horizontal shift of the input (pixels)")
ax.set_ylabel("similarity to unshifted\n(cosine)")
lm.save(fig, __file__, "ch02_pool_shift")
