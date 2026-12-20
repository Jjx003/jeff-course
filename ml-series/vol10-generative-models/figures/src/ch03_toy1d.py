"""Chapter 3: watching a one-dimensional GAN learn (Figure ch03_toy1d).

Real data (synthetic): 0.4 N(-1.5, 0.4^2) + 0.6 N(1.5, 0.5^2).
Generator: 1-32-32-1 tanh MLP fed z ~ N(0, 1); discriminator: 1-32-32-1 leaky-ReLU MLP
with a sigmoid output.  Adam (lr 5e-4, beta1 0.5), batch 256, one D step then
one non-saturating G step per iteration (ch03_common).  Each panel shows the
data density (green), a histogram of 20,000 generator samples (accent) and
the discriminator's output D(x) (dark line) at one moment of training.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch03_common import MLP, Adam, d_step, g_step, sig

lm.setup(accent="C2185B")
rng = np.random.default_rng(6)


def data(n):
    k = rng.random(n) < 0.4
    return np.where(k, rng.normal(-1.5, 0.4, n), rng.normal(1.5, 0.5, n))[:, None]


def pdata(x):
    g = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
    return 0.4 * g(-1.5, 0.4) + 0.6 * g(1.5, 0.5)


G = MLP([1, 32, 32, 1], rng, act="tanh")
D = MLP([1, 32, 32, 1], rng)
oG, oD = Adam(G.params(), lr=5e-4), Adam(D.params(), lr=5e-4)
snaps = [0, 300, 1500, 12000]
xs = np.linspace(-4, 4, 400)
zf = np.random.default_rng(1).standard_normal((20000, 1))
out = {}
for it in range(max(snaps) + 1):
    if it in snaps:
        out[it] = (G.forward(zf)[:, 0], sig(D.forward(xs[:, None]))[:, 0])
    d_step(G, D, oD, data(256), rng.standard_normal((256, 1)))
    g_step(G, D, oG, rng.standard_normal((256, 1)))

fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.75), sharey=True,
                        gridspec_kw=dict(wspace=0.08))
bins = np.linspace(-4, 4, 81)
for ax, it in zip(axs, snaps):
    s, dv = out[it]
    ax.fill_between(xs, pdata(xs), color=lm.GREEN, alpha=0.18, lw=0)
    ax.plot(xs, pdata(xs), color=lm.GREEN, lw=1.3)
    h, _ = np.histogram(s, bins=bins, density=True)
    ax.stairs(np.minimum(h, 1.25), bins, fill=True, color=lm.ACCENT, alpha=0.35, lw=0)
    ax.stairs(np.minimum(h, 1.25), bins, color=lm.ACCENT, lw=0.7)
    ax.axhline(0.5, color=lm.GRAY, lw=0.6, ls=":")
    ax.plot(xs, dv, color=lm.INK, lw=1.3)
    ax.set_xlim(-4, 4); ax.set_ylim(0, 1.12)
    ax.set_xticks([-3, 0, 3])
    ax.set_title(f"step {it}", fontsize=8.5, pad=2)
    ax.set_xlabel("$x$", labelpad=0)
axs[0].set_yticks([0, 0.5, 1])
axs[0].text(-3.9, 0.9, "$D(x)$", fontsize=8, color=lm.INK)
axs[0].text(1.6, 0.86, "$p_g$", fontsize=8.5, color=lm.ACCENT)
axs[1].text(2.25, 0.36, "$p_{\\mathrm{data}}$", fontsize=8.5, color=lm.GREEN)
axs[3].text(3.9, 0.56, "$D = \\frac{1}{2}$", fontsize=7.5, color=lm.GRAY, ha="right")
lm.save(fig, __file__, "ch03_toy1d")
