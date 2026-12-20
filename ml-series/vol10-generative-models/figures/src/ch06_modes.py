"""Chapter 6, figure ch06_modes: Langevin dynamics cannot see the relative
weights of well-separated bumps; annealing through noise levels fixes it.

Data: 0.8 N(-2, 0.35^2) + 0.2 N(2, 0.35^2), exact scores of every noised
version (a mixture stays a mixture when Gaussian noise is added).
(a) the noised densities p_sigma for a few sigma.
(b) 20,000 plain Langevin chains, uniform start on [-6, 6], eta = 0.002,
    3,000 steps.
(c) annealed Langevin: 12 geometric noise levels from 4 down to 0.05,
    100 steps each with eta_i = 0.1 sigma_i^2, then 200 plain steps.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M = Mixture([0.8, 0.2], [[-2.0], [2.0]], [0.35 ** 2] * 2)
xs = np.linspace(-5.5, 5.5, 800)[:, None]
pt = np.exp(M.logpdf(xs))
N = 20000

rng = np.random.default_rng(0)
x = rng.uniform(-6, 6, (N, 1))
for _ in range(3000):
    x = x + 0.002 * M.score(x) + np.sqrt(2 * 0.002) * rng.standard_normal(x.shape)
plain = x[:, 0]

sig = np.geomspace(4, 0.05, 12)
x = rng.uniform(-6, 6, (N, 1))
for s in sig:
    e = 0.1 * s * s
    for _ in range(100):
        x = x + e * M.score(x, 1.0, s) + np.sqrt(2 * e) * rng.standard_normal(x.shape)
for _ in range(200):
    x = x + 0.002 * M.score(x) + np.sqrt(2 * 0.002) * rng.standard_normal(x.shape)
ann = x[:, 0]
fp, fa = (plain < 0).mean(), (ann < 0).mean()
print(f"fraction in left bump: plain {fp:.3f}, annealed {fa:.3f} (target 0.8)")

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.75), gridspec_kw=dict(wspace=0.18))
ax = axs[0]
cols = [lm.GOLD, lm.GREEN, lm.BLUE, lm.ACCENT]
for s, c in zip([3.0, 1.0, 0.3, 0.0], cols):
    p = np.exp(M.logpdf(xs, 1.0, s))
    ax.plot(xs[:, 0], p, color=c, lw=1.3)
ax.text(3.0, 0.12, r"$\sigma=3$", color=lm.GOLD, fontsize=8)
ax.text(2.55, 0.205, r"$\sigma=1$", color=lm.GREEN, fontsize=8)
ax.text(2.6, 0.33, r"$\sigma=0.3$", color=lm.BLUE, fontsize=8)
ax.text(-1.45, 0.86, "data", color=lm.ACCENT, fontsize=8)
ax.set_ylim(0, 1.15)
ax.set_title(r"(a) noised densities $p_\sigma$", fontsize=8.5, pad=3)

bins = np.linspace(-5.5, 5.5, 89)
for ax, smp, fr, title in [(axs[1], plain, fp, "(b) plain Langevin"),
                           (axs[2], ann, fa, "(c) annealed Langevin")]:
    ax.hist(smp, bins=bins, density=True, color=lm.CORAL, alpha=0.55, lw=0)
    ax.plot(xs[:, 0], pt, color=lm.ACCENT, lw=1.1)
    ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.text(-2.0, 1.03, f"{fr:.2f}", ha="center", fontsize=8, color=lm.INK)
    ax.text(2.0, 1.03, f"{1 - fr:.2f}", ha="center", fontsize=8, color=lm.INK)
for ax in axs:
    ax.set_yticks([])
    ax.set_xlabel("$x$", labelpad=1)
axs[1].text(-1.35, 0.72, "target\n0.80", ha="left", fontsize=7, color="#777777")
axs[1].text(2.65, 0.62, "target\n0.20", ha="left", fontsize=7, color="#777777")
lm.save(fig, __file__, "ch06_modes")
