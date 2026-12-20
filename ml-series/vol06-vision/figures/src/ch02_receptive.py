"""Chapter 2: receptive fields.

ch02_rf_cone:   which inputs a top-layer neuron can see, in 1-D, computed from
                the connectivity (neuron i of a layer reads S*i+u, u<K below).
ch02_rf_growth: receptive-field size vs depth from the recurrence
                r_l = r_{l-1} + (K_l - 1) j_{l-1},  j_l = j_{l-1} S_l.
ch02_erf:       'effective' receptive field of a stack of 3x3 averaging layers
                (all weights 1/9, no nonlinearity): the influence of each input
                pixel on the centre output is the L-fold convolution of 3x3 boxes.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from math import erf, sqrt

lm.setup(accent="AF601A")


# ------------------------------------------------------------ cone
def cone(ax, layers, n0, title):
    """layers: list of (K, S). Draw neurons at the centre of their RF."""
    xs = [np.arange(n0, dtype=float)]
    j = 1
    for K, S in layers:
        prev = xs[-1]
        n = (len(prev) - K) // S + 1
        xs.append(np.array([prev[S * i:S * i + K].mean() for i in range(n)]))
    L = len(layers)
    # choose the top neuron nearest the middle
    top = int(np.argmin(np.abs(xs[L] - xs[0].mean())))
    active = [set() for _ in range(L + 1)]
    active[L] = {top}
    edges = []
    for l in range(L, 0, -1):
        K, S = layers[l - 1]
        for i in active[l]:
            for u in range(K):
                active[l - 1].add(S * i + u)
                edges.append((l, i, l - 1, S * i + u))
    # faint all edges
    for l in range(1, L + 1):
        K, S = layers[l - 1]
        for i in range(len(xs[l])):
            for u in range(K):
                ax.plot([xs[l][i], xs[l - 1][S * i + u]], [l, l - 1],
                        color="#E2E2E2", lw=0.5, zorder=1)
    for (l, i, l2, i2) in edges:
        ax.plot([xs[l][i], xs[l2][i2]], [l, l2], color=lm.ACCENT, lw=1.0, zorder=2)
    for l in range(L + 1):
        for i, x in enumerate(xs[l]):
            on = i in active[l]
            ax.scatter([x], [l], s=30 if on else 18, zorder=3,
                       c=lm.ACCENT if on else "white",
                       edgecolors=lm.ACCENT if on else "#AAAAAA", linewidths=0.8)
        lab = "input" if l == 0 else f"layer {l}"
        if l > 0:
            K, S = layers[l - 1]
            lab += f"\n$K={K},S={S}$"
        ax.text(-1.3, l, lab, ha="right", va="center", fontsize=8)
        if l > 0 or True:
            lo = min(xs[l][i] for i in active[l]); hi = max(xs[l][i] for i in active[l])
    lo = min(active[0]); hi = max(active[0])
    ax.annotate("", xy=(lo - 0.3, -0.42), xytext=(hi + 0.3, -0.42),
                arrowprops=dict(arrowstyle="<->", color=lm.ACCENT, lw=0.9))
    ax.text((lo + hi) / 2, -0.62, f"receptive field = {hi - lo + 1} inputs", ha="center",
            va="top", fontsize=8.5, color=lm.ACCENT)
    ax.set_xlim(-5.6, n0 - 0.2)
    ax.set_ylim(-1.05, L + 0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=8.5, loc="left")


fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                         gridspec_kw=dict(width_ratios=[1, 1.25]))
cone(axes[0], [(3, 1)] * 3, 11, "(a) three layers of width-3 filters, stride 1")
cone(axes[1], [(3, 2), (3, 1), (3, 1)], 15, "(b) the same, but layer 1 has stride 2")
fig.subplots_adjust(wspace=0.08, left=0.0, right=1.0)
lm.save(fig, __file__, "ch02_rf_cone")


# ------------------------------------------------------------ growth
def rf_curve(layers):
    r, j, out = 1, 1, []
    for kind, K, S in layers:
        r += (K - 1) * j
        j *= S
        if kind == "conv":
            out.append(r)
    return np.array(out)


plain = [("conv", 3, 1)] * 16
vgg = []
for nb in [2, 2, 3, 3, 3]:
    vgg += [("conv", 3, 1)] * nb + [("pool", 2, 2)]
vgg_r = []
r, j = 1, 1
for kind, K, S in vgg:
    r += (K - 1) * j; j *= S
    if kind == "conv":
        vgg_r.append(r)
vgg_r[-1] = vgg_r[-1]  # last conv (before final pool)
vgg_r = np.array(vgg_r)
dil = np.array([2 ** (l + 1) - 1 for l in range(1, 9)])  # 3x3, dilation 2^(l-1)
s2 = [("conv", 3, 2)] + [("conv", 3, 1)] * 15

fig, ax = lm.figure(3.9, aspect=0.64)
x16 = np.arange(1, 17)
YMAX = 305
ax.axhline(224, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)))
ax.text(19.6, 219, "width of a $224\\times224$ image", fontsize=7.5, color=lm.GRAY, va="top", ha="right")
ax.plot(x16, rf_curve(plain), "-o", ms=2.8, color=lm.BLUE)
ax.plot(np.arange(1, 14), vgg_r, "-o", ms=2.8, color=lm.ACCENT)
ax.plot(np.arange(1, 9), dil, "-o", ms=2.8, color=lm.PURPLE, clip_on=True)
ax.text(16.3, rf_curve(plain)[-1], "$3\\times3$, stride 1", color=lm.BLUE, fontsize=7.5, va="center")
ax.text(13.4, vgg_r[-1] - 18, "$3\\times3$ with a $2\\times2$\npool after each block", color=lm.ACCENT,
        fontsize=7.5, va="center")
ax.text(7.6, 300, "$3\\times3$, dilation\ndoubling each layer\n(511 by layer 8)", color=lm.PURPLE,
        fontsize=7.5, va="top", ha="left")
ax.set_xlim(0.5, 19.8); ax.set_ylim(0, YMAX)
ax.set_xticks([1, 4, 8, 12, 16])
ax.set_xlabel("number of convolutional layers")
ax.set_ylabel("receptive field (pixels)")
lm.save(fig, __file__, "ch02_rf_growth")
print("plain", rf_curve(plain)); print("vgg", vgg_r); print("dil", dil)

# ------------------------------------------------------------ effective RF
G = 41
c = G // 2
box = np.ones((3, 3)) / 9.0


def conv_full(a, k):
    out = np.zeros((a.shape[0] + 2, a.shape[1] + 2))
    for u in range(3):
        for v in range(3):
            out[u:u + a.shape[0], v:v + a.shape[1]] += k[u, v] * a
    return out


def influence(L):
    m = np.ones((1, 1))
    for _ in range(L):
        m = conv_full(m, box)
    canvas = np.zeros((G, G))
    h = m.shape[0] // 2
    canvas[c - h:c + h + 1, c - h:c + h + 1] = m
    return canvas


fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.0))
Ls = [2, 6, 16]
cm = lm.cmap("accent")
for k, L in enumerate(Ls):
    a = fig.add_axes([0.0 + k * 0.185, 0.17, 0.17, 0.17 * 6.4 / 2.0])
    m = influence(L)
    a.imshow(m / m.max(), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    rf = 2 * L + 1
    a.add_patch(Rectangle((c - L - 0.5, c - L - 0.5), rf, rf, fill=False, ec=lm.BLUE, lw=1.0, ls="--"))
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_color("#CCCCCC"); sp.set_linewidth(0.5)
    a.set_title(f"$L={L}$: RF $={rf}\\times{rf}$", fontsize=7.5)

# profiles: 1-D section through the centre of the L=16 map
ax = fig.add_axes([0.585, 0.2, 0.18, 0.66])
m = influence(16)[c]
xs = np.arange(G) - c
ax.bar(xs, m / m.max(), width=0.85, color=lm.ACCENT, alpha=0.85)
sig = np.sqrt(2 * 16 / 3)
xx = np.linspace(-20, 20, 400)
ax.plot(xx, np.exp(-xx ** 2 / (2 * sig ** 2)), color=lm.INK, lw=0.9, ls="--")
ax.axvspan(-16.5, 16.5, color=lm.BLUE, alpha=0.08, lw=0)
ax.set_xlim(-20, 20); ax.set_yticks([0, 1]); ax.set_xticks([-16, 0, 16])
ax.set_title("centre row, $L=16$", fontsize=7.5)
ax.text(-19, 0.93, "Gaussian,\n$\\sigma=\\sqrt{2L/3}$", fontsize=7, ha="left", va="top")
ax.set_xlabel("offset (pixels)", fontsize=7.5)


# width containing 95% of the influence vs theoretical RF
def w95(L):
    p = np.array([1.0])
    for _ in range(L):
        p = np.convolve(p, np.ones(3) / 3)
    cs = np.cumsum(p); n = len(p); h = n // 2
    for w in range(0, h + 1):
        if p[h - w:h + w + 1].sum() >= 0.95:
            return 2 * w + 1


ax2 = fig.add_axes([0.835, 0.2, 0.16, 0.66])
LL = np.arange(1, 33)
ax2.plot(LL, 2 * LL + 1, color=lm.BLUE, lw=1.4)
ax2.plot(LL, [w95(L) for L in LL], color=lm.ACCENT, lw=1.4)
ax2.text(2, 62, "theoretical", color=lm.BLUE, fontsize=7, ha="left", va="top")
ax2.text(31, w95(31) + 3, "95% of\ninfluence", color=lm.ACCENT, fontsize=7, ha="right", va="bottom")
ax2.set_xlabel("depth $L$", fontsize=7.5)
ax2.set_title("width (pixels)", fontsize=7.5)
ax2.set_xticks([1, 16, 32]); ax2.set_yticks([0, 30, 60])
lm.save(fig, __file__, "ch02_erf")
print("w95", [(L, w95(L)) for L in [2, 6, 16, 32]])
