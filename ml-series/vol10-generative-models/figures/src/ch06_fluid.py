"""Chapter 6, figure ch06_fluid: probability behaves like a fluid.

(a) Drift only: every point moves with velocity v(x) = -0.6 x for a time
    0.5, i.e. x -> x e^{-0.3}.  Exact new density p(x e^{0.3}) e^{0.3}
    (change of variables).  The density rises where the flow converges.
(b) Diffusion only: Gaussian noise of variance g^2 tau = 0.15 is added,
    so the new density is the old one convolved with N(0, 0.15) (exact,
    since the start is a Gaussian mixture).  The density falls where the
    curve bends down (peaks) and rises where it bends up (valley, tails).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M = Mixture([0.5, 0.5], [[-1.3], [1.1]], [0.35 ** 2, 0.45 ** 2])
xs = np.linspace(-3.5, 3.5, 700)
p0 = np.exp(M.logpdf(xs[:, None]))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.85), sharey=True,
                        gridspec_kw=dict(wspace=0.08))
# (a) drift
k = 0.3
p1 = np.exp(M.logpdf((xs * np.exp(k))[:, None])) * np.exp(k)
ax = axs[0]
ax.fill_between(xs, p0, p1, where=p1 > p0, color=lm.GREEN, alpha=0.25, lw=0)
ax.fill_between(xs, p0, p1, where=p1 < p0, color=lm.CORAL, alpha=0.25, lw=0)
ax.plot(xs, p0, color=lm.GRAY, lw=1.1)
ax.plot(xs, p1, color=lm.ACCENT, lw=1.3)
for xa in np.linspace(-3.0, 3.0, 9):
    if abs(xa) < 1e-9:
        continue
    L = -0.6 * xa * 0.35
    ax.annotate("", xy=(xa + L, -0.045), xytext=(xa, -0.045),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.8))
ax.text(0.0, -0.165, r"velocity $v(x) = -0.6x$", ha="center", fontsize=7.5, color=lm.INK)
ax.set_title("(a) drift carries mass", fontsize=8.5, pad=3)
ax.text(-3.4, 0.74, "before", color=lm.GRAY, fontsize=7.5)
ax.text(-3.4, 0.66, "after", color=lm.ACCENT, fontsize=7.5)

# (b) diffusion
p2 = np.exp(M.logpdf(xs[:, None], 1.0, np.sqrt(0.15)))
ax = axs[1]
ax.fill_between(xs, p0, p2, where=p2 > p0, color=lm.GREEN, alpha=0.25, lw=0)
ax.fill_between(xs, p0, p2, where=p2 < p0, color=lm.CORAL, alpha=0.25, lw=0)
ax.plot(xs, p0, color=lm.GRAY, lw=1.1)
ax.plot(xs, p2, color=lm.ACCENT, lw=1.3)
ax.set_title("(b) noise spreads mass", fontsize=8.5, pad=3)
lm.annotate(ax, "bends down:\nfalls", (-1.35, 0.50), (-3.4, 0.68), color=lm.CORAL)
lm.annotate(ax, "bends up:\nrises", (-0.2, 0.14), (1.2, 0.70), color=lm.GREEN)
for ax in axs:
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_ylim(-0.2, 0.86)
    ax.set_xlabel("$x$", labelpad=1)
lm.save(fig, __file__, "ch06_fluid")
