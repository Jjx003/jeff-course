"""Chapter 7: sinusoidal positional encodings (Vaswani et al. 2017).

PE[t, 2i] = sin(t * w_i), PE[t, 2i+1] = cos(t * w_i), w_i = 10000^(-2i/d).
  ch07_sinusoid.pdf  (a) the encoding matrix for d = 128, t = 0..99;
                     (b) three (sin, cos) pairs as clock hands, at t = 0..9.
  ch07_offset.pdf    (a) the Gram matrix PE PE^T (constant along diagonals);
                     (b) PE(t).PE(t+k) against k for three starting t.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


def pe(n, d):
    t = np.arange(n)[:, None]
    i = np.arange(d // 2)[None]
    w = 10000.0 ** (-2 * i / d)
    P = np.zeros((n, d))
    P[:, 0::2] = np.sin(t * w)
    P[:, 1::2] = np.cos(t * w)
    return P


d = 128
P = pe(100, d)
cm = lm.cmap("diverging")

# ---------------------------------------------------------------- sinusoid
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.7))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.10)
a1 = fig.add_subplot(gs[0])
# show the sines (even j) as the left half and the cosines (odd j) as the right half
Pshow = np.hstack([P[:, 0::2], P[:, 1::2]])
im = a1.imshow(Pshow, aspect="auto", cmap=cm, vmin=-1, vmax=1, interpolation="nearest")
a1.set_xticks([0, 32, 64, 96])
a1.set_xticklabels(["0", "32", "0", "32"])
a1.set_xlabel("pair index $i$:  sines (left) | cosines (right)")
a1.set_ylabel("position $t$")
a1.axvline(63.5, color="white", lw=1.5)
a1.set_title("(a) $\\mathbf{p}_t$ for $t=0,\\dots,99$ ($d=128$)", loc="left")
cb = fig.colorbar(im, ax=a1, fraction=0.045, pad=0.02, ticks=[-1, 0, 1])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)
for x, lab in [(12, "fast"), (50, "slow"), (76, "fast"), (114, "slow")]:
    a1.text(x, 92, lab, fontsize=7.5, ha="center", color=lm.INK, bbox=box)

a2 = fig.add_subplot(gs[1])
pairs = [(0, lm.CORAL), (12, lm.PURPLE), (28, lm.BLUE)]
ts = np.arange(10)
for k, (i, col) in enumerate(pairs):
    cx = k * 2.42
    w = 10000.0 ** (-2 * i / d)
    th = np.linspace(0, 2 * np.pi, 200)
    a2.plot(cx + np.cos(th), np.sin(th), color="#DDDDDD", lw=0.8)
    # (sin wt, cos wt) drawn with sin on x and cos on y: the hand starts at 12 o'clock
    xs, ys = np.sin(w * ts), np.cos(w * ts)
    for t in ts:
        a2.plot([cx, cx + xs[t]], [0, ys[t]], color=col, lw=0.7,
                alpha=0.25 + 0.75 * t / 9)
    a2.scatter(cx + xs, ys, c=[col] * len(ts), s=10, zorder=3,
               alpha=np.linspace(0.3, 1, len(ts)))
    a2.text(cx, -1.45, f"pair {i}", ha="center", fontsize=8, color=col)
    a2.text(cx, -1.85, f"$\\omega_{{{i}}}={w:.3g}$", ha="center", fontsize=7.5, color=col)
a2.text(0.12, 1.1, "$t=0$", fontsize=7, color=lm.GRAY, ha="left")
a2.text(2.42 + 0.62, 0.95, "$t=9$", fontsize=7, color=lm.PURPLE, ha="left")
a2.set_xlim(-1.12, 5.98)
a2.set_ylim(-2.05, 1.3)
a2.set_aspect("equal")
a2.axis("off")
a2.set_title("(b) each pair is a clock hand, $t=0,\\dots,9$", loc="left")
lm.save(fig, __file__, "ch07_sinusoid")

# ---------------------------------------------------------------- offset
P = pe(64, 64)
G = P @ P.T
fig, (b1, b2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.45))
seq = LinearSegmentedColormap.from_list("s", ["#F8F9FB", lm.ACCENT])
im = b1.imshow(G, cmap=seq, interpolation="nearest")
b1.set_xlabel("position $s$")
b1.set_ylabel("position $t$")
b1.set_title("(a) $\\mathbf{p}_t\\cdot\\mathbf{p}_s$ ($d=64$)", loc="left")
cb = fig.colorbar(im, ax=b1, fraction=0.046, pad=0.03)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
ks = np.arange(-40, 41)
Pbig = pe(400, 64)
for t0, col, ls in [(60, lm.ACCENT, "-"), (150, lm.GOLD, (0, (4, 3))),
                    (300, lm.BLUE, (0, (1, 2)))]:
    b2.plot(ks, [Pbig[t0] @ Pbig[t0 + k] for k in ks], color=col, ls=ls, lw=1.6,
            label=f"$t={t0}$")
b2.set_xlabel("offset $k$")
b2.set_ylabel("$\\mathbf{p}_t\\cdot\\mathbf{p}_{t+k}$")
b2.set_title("(b) the similarity depends only on the offset", loc="left")
b2.legend(loc="lower right", fontsize=7.5, handlelength=2.2,
           title="three starting points;\nthe curves coincide", title_fontsize=7.5)
b2.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
lm.annotate(b2, "$d/2=32$ at $k=0$", xy=(0, 32), xytext=(9, 30.5))
b2.set_ylim(-2, 34)
lm.save(fig, __file__, "ch07_offset")
