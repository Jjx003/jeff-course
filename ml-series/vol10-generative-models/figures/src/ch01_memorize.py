"""Chapter 1: the memorisation trap in density estimation (Figure ch01_memorize).

True density: 0.6 N(-1, 0.5^2) + 0.4 N(1.5, 0.8^2).  40 training points and
4000 held-out test points are drawn from it (seeded).  A Gaussian kernel
density estimate with bandwidth h is fitted to the training points.
(a)-(c): the estimate at three bandwidths against the truth.
(d): average log-likelihood of training and test points as h varies.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")


def true_pdf(x):
    g = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return 0.6 * g(x, -1, 0.5) + 0.4 * g(x, 1.5, 0.8)


def draw(n, rng):
    k = rng.random(n) < 0.6
    return np.where(k, rng.normal(-1, 0.5, n), rng.normal(1.5, 0.8, n))


def kde(x, data, h):
    z = (x[:, None] - data[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(1) / (len(data) * h * np.sqrt(2 * np.pi))


rng = np.random.default_rng(7)
tr = draw(40, rng); te = draw(4000, rng)
hs = np.logspace(-3, 0.6, 150)
ll_tr = np.array([np.log(kde(tr, tr, h)).mean() for h in hs])
ll_te = np.array([np.log(np.maximum(kde(te, tr, h), 1e-300)).mean() for h in hs])
hbest = hs[ll_te.argmax()]
ll_true = np.log(true_pdf(te)).mean()
print("best h", hbest, "test ll", ll_te.max(), "true-density test ll", ll_true)
for h in [0.03, 0.3, 1.5]:
    print(h, "train", np.log(kde(tr, tr, h)).mean(), "test", np.log(np.maximum(kde(te, tr, h), 1e-300)).mean())

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.15))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35], height_ratios=[1, 1], wspace=0.3, hspace=0.75)
xs = np.linspace(-3.2, 4.4, 1500)
panels = [(0.03, "(a) $h = 0.03$: memorises", gs[0, 0]),
          (0.3, "(b) $h = 0.3$: about right", gs[0, 1]),
          (1.5, "(c) $h = 1.5$: oversmooths", gs[1, 0])]
for h, title, g in panels:
    ax = fig.add_subplot(g)
    ax.fill_between(xs, true_pdf(xs), color=lm.GRAY, alpha=0.22, lw=0)
    ax.plot(xs, kde(xs, tr, h), color=lm.ACCENT, lw=1.1)
    ax.plot(tr, np.full_like(tr, -0.04), "|", color=lm.INK, ms=4, mew=0.6)
    ax.set_ylim(-0.08, 0.75 if h > 0.1 else 0.75); ax.set_xlim(-3.2, 4.4)
    ax.set_yticks([]); ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=8, loc="left", pad=2)
    if h == 0.03:
        ax.text(4.35, 0.7, "spikes run\noff the chart", fontsize=7, ha="right", va="top", color=lm.ACCENT, linespacing=1.0,
                bbox=dict(fc="white", ec="none", pad=0.6))
# legend panel
ax = fig.add_subplot(gs[1, 1]); ax.axis("off")
ax.fill_between([0.0, 0.18], [0.70, 0.70], [0.88, 0.88], color=lm.GRAY, alpha=0.22, lw=0, transform=ax.transAxes)
ax.text(0.24, 0.79, "true density", fontsize=7.5, va="center", transform=ax.transAxes)
ax.plot([0.0, 0.18], [0.45, 0.45], color=lm.ACCENT, lw=1.1, transform=ax.transAxes)
ax.text(0.24, 0.45, "kernel estimate", fontsize=7.5, va="center", transform=ax.transAxes)
ax.plot([0.09], [0.12], "|", color=lm.INK, ms=5, mew=0.7, transform=ax.transAxes)
ax.text(0.24, 0.12, "40 training points", fontsize=7.5, va="center", transform=ax.transAxes)

ax = fig.add_subplot(gs[:, 2])
ax.semilogx(hs, ll_tr, color=lm.GRAY, lw=1.4)
ax.semilogx(hs, ll_te, color=lm.ACCENT, lw=1.6)
ax.axhline(ll_true, color=lm.INK, lw=0.6, ls=":")
ax.text(0.0011, ll_true + 0.12, "using the true density", fontsize=7, color=lm.INK, va="bottom")
ax.set_ylim(-5.5, 3.2)
ax.set_xlabel("bandwidth $h$ (log scale)", labelpad=1)
ax.set_ylabel("average log-likelihood", labelpad=1)
i = np.searchsorted(hs, 0.004); lm.annotate(ax, "training points", (hs[i], ll_tr[i]), (0.007, 1.75), color="#666666")
ax.text(0.09, -4.6, "held-out points", color=lm.ACCENT, fontsize=7.5)
ax.plot(hbest, ll_te.max(), "o", ms=4, color=lm.ACCENT)
lm.annotate(ax, "best on\nheld-out data", (hbest, ll_te.max()), (0.75, 0.2), color=lm.INK)
ax.set_title("(d) training vs held-out likelihood", fontsize=8, loc="left", pad=2)
lm.save(fig, __file__, "ch01_memorize")
