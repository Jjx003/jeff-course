"""Chapter 6, figure ch06_dsm: denoising score matching in one dimension.

Data: the two-bump density of ch06_score.  Noise level sigma = 0.5.
(a) clean density p (dashed) and noised density p_sigma (solid), with a
    histogram of noisy samples x~ = x + sigma eps.
(b) the regression problem: 1,500 pairs (x~, target -eps/sigma) and a
    least-squares fit (40 Gaussian bumps as features, 200,000 pairs)
    against the exact score of p_sigma.
(c) Tweedie's formula: the denoiser x~ + sigma^2 * score(x~) = E[x | x~],
    computed from the FITTED score, against the exact posterior mean.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M1 = Mixture([0.4, 0.6], [[-1.6], [1.3]], [0.45 ** 2, 0.7 ** 2])
SIG = 0.5
rng = np.random.default_rng(0)
n = 200000
x = M1.sample(n, rng)[:, 0]
e = rng.standard_normal(n)
xt = x + SIG * e
y = -e / SIG

centres = np.linspace(-4.5, 4.5, 40)
W = 0.35


def feats(u):
    return np.exp(-0.5 * ((u[:, None] - centres[None]) / W) ** 2)


F = feats(xt)
coef = np.linalg.solve(F.T @ F + 1e-3 * np.eye(len(centres)), F.T @ y)
xs = np.linspace(-4.0, 4.0, 500)
fit = feats(xs) @ coef
true = M1.score(xs[:, None], 1.0, SIG)[:, 0]
mask = np.abs(xs) < 3.5
print("max |fit - true| on [-3.5, 3.5]:", np.abs(fit - true)[mask].max())
print("target std:", y.std())

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95), gridspec_kw=dict(wspace=0.36))
ax = axs[0]
ax.hist(xt, bins=np.linspace(-4, 4, 70), density=True, color=lm.BLUE, alpha=0.25, lw=0)
ax.plot(xs, np.exp(M1.logpdf(xs[:, None])), color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
ax.plot(xs, np.exp(M1.logpdf(xs[:, None], 1.0, SIG)), color=lm.BLUE, lw=1.4)
ax.set_yticks([])
ax.set_xlabel(r"$\tilde x$", labelpad=1)
ax.text(-3.9, 0.36, "clean $p$", color="#666666", fontsize=7.5)
ax.text(2.0, 0.27, r"noisy $p_\sigma$", color=lm.BLUE, fontsize=7.5)
ax.set_ylim(0, 0.42)
ax.set_title(r"(a) add noise, $\sigma = 0.5$", fontsize=8.5, pad=3)

ax = axs[1]
k = rng.choice(n, 1500, replace=False)
ax.scatter(xt[k], y[k], s=1.5, lw=0, color=lm.GRAY, alpha=0.45)
ax.plot(xs, true, color=lm.BLUE, lw=2.6, alpha=0.45)
ax.plot(xs, fit, color=lm.CORAL, lw=1.1)
ax.set_ylim(-8, 8)
ax.set_xlim(-4, 4)
ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=0)
ax.set_xlabel(r"$\tilde x$", labelpad=1)
ax.set_ylabel(r"target $-\epsilon/\sigma$", labelpad=1)
lm.annotate(ax, "fitted\ncurve", (-0.4, float((feats(np.array([-0.4])) @ coef)[0])), (-3.8, 4.6), color=lm.CORAL)
lm.annotate(ax, r"exact score of $p_\sigma$", (2.6, float(M1.score(np.array([[2.6]]), 1.0, SIG)[0, 0])),
            (-0.5, -7.2), color=lm.BLUE)
ax.set_title("(b) regress on noisy targets", fontsize=8.5, pad=3)

ax = axs[2]
den_fit = xs + SIG ** 2 * fit
den_true = M1.x0_hat(xs[:, None], 1.0, SIG)[:, 0]
ax.plot(xs, xs, color="#bbbbbb", lw=0.7, ls=(0, (3, 2)))
ax.plot(xs, den_true, color=lm.BLUE, lw=2.6, alpha=0.45)
ax.plot(xs, den_fit, color=lm.CORAL, lw=1.1)
for m in (-1.6, 1.3):
    ax.axhline(m, color=lm.ACCENT, lw=0.5, alpha=0.5, ls=(0, (1, 2)))
ax.text(3.9, -1.55, "bump\ncentres", color=lm.ACCENT, fontsize=7, ha="right", va="bottom", alpha=0.8)
ax.text(-3.8, 3.0, r"no change: $\hat{x}=\tilde x$", color="#888888", fontsize=7)
ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
ax.set_xlabel(r"$\tilde x$", labelpad=1)
ax.set_ylabel(r"$\tilde x + \sigma^2 s(\tilde x)$", labelpad=1)
ax.set_title("(c) the score denoises", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch06_dsm")
