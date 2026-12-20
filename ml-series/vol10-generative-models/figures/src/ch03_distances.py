"""Chapter 3: why Jensen-Shannon gives no signal when distributions don't
overlap, and the Wasserstein distance does (Figure ch03_distances).

(a) Distances between p = N(0, s^2) and q = N(theta, s^2) as the offset theta
    varies, for s = 0.1: Jensen-Shannon (numerical integration, nats), KL
    (exactly theta^2 / (2 s^2)) and Wasserstein-1 (exactly |theta|).  The
    grey line is JS between point masses at 0 and theta (log 2 unless theta=0).
(b) Real data N(-2, 0.3^2) and fakes N(2, 0.3^2) with the optimal
    discriminator D* = p/(p+q).
(c) The same pair with an optimal 1-Lipschitz critic for W1, built from
    f'(x) = sign(F_q(x) - F_p(x)) (F = CDF) and shifted so f(0) = 0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="C2185B")
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95),
                        gridspec_kw=dict(wspace=0.36, width_ratios=[1.1, 1, 1]))

# (a)
s = 0.1
xg = np.linspace(-3, 4, 70001); dx = xg[1] - xg[0]
th = np.linspace(-1.5, 1.5, 241)


def js(a, b):
    m = 0.5 * (a + b)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(a > 0, a * np.log(a / m), 0.0)
        t2 = np.where(b > 0, b * np.log(b / m), 0.0)
    return 0.5 * (np.nansum(t1) + np.nansum(t2)) * dx


p0 = norm.pdf(xg, 0, s)
J = np.array([js(p0, norm.pdf(xg, t, s)) for t in th])
ax = axs[0]
ax.plot(th, np.abs(th), color=lm.BLUE)
ax.plot(th, J, color=lm.ACCENT)
ax.plot(th, th ** 2 / (2 * s * s), color=lm.GOLD, lw=1.2, ls="--")
ax.hlines(np.log(2), -1.5, 1.5, color=lm.GRAY, lw=0.8, ls=":")
ax.set_xlim(-1.5, 1.5); ax.set_ylim(0, 1.55)
ax.set_xlabel("offset $\\theta$", labelpad=1)
ax.set_yticks([0, np.log(2), 1.5]); ax.set_yticklabels(["0", "$\\log 2$", "1.5"])
ax.text(0.83, 1.12, "$W_1$", color=lm.BLUE, fontsize=8)
ax.text(-1.45, 0.76, "JS", color=lm.ACCENT, fontsize=8)
ax.text(0.25, 1.3, "KL", color=lm.GOLD, fontsize=8)
ax.set_title("(a) distance vs. offset", fontsize=8.5, loc="left", pad=3)

# (b), (c)
x = np.linspace(-4, 4, 2001)
p = norm.pdf(x, -2, 0.3); q = norm.pdf(x, 2, 0.3)
Fp = norm.cdf(x, -2, 0.3); Fq = norm.cdf(x, 2, 0.3)
dstar = p / (p + q + 1e-300)
fprime = np.sign(Fq - Fp)
f = np.concatenate([[0], np.cumsum(0.5 * (fprime[1:] + fprime[:-1]) * np.diff(x))])
f -= np.interp(0, x, f)
for ax, title in zip(axs[1:], ["(b) discriminator $D^*$", "(c) Wasserstein critic $f$"]):
    ax.fill_between(x, p / p.max() * 0.9, color=lm.GREEN, alpha=0.2, lw=0)
    ax.fill_between(x, q / q.max() * 0.9, color=lm.ACCENT, alpha=0.2, lw=0)
    ax.set_xlim(-4, 4); ax.set_xticks([-2, 0, 2])
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title(title, fontsize=8.5, loc="left", pad=3)
    ax.text(-2, 0.97, "real", color=lm.GREEN, fontsize=7.5, ha="center")
    ax.text(2, 0.97, "fake", color=lm.ACCENT, fontsize=7.5, ha="center")
ax = axs[1]
ax.plot(x, dstar, color=lm.INK, lw=1.4)
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1])
lm.annotate(ax, "flat: zero\ngradient\nat the fakes", (2.0, 0.02), (0.15, 0.42), color=lm.INK)
ax = axs[2]
ax2 = ax
ax.set_ylim(0, 1.12); ax.set_yticks([])
fs = 0.5 + f / 8.5       # draw f on the same visual scale (affine rescale)
ax.plot(x, fs, color=lm.BLUE, lw=1.4)
lm.annotate(ax, "constant slope:\nfakes pushed\ntowards data", (2.0, np.interp(2.0, x, fs)), (-0.75, 0.66), color=lm.BLUE)
ax.spines["left"].set_visible(False)
lm.save(fig, __file__, "ch03_distances")
print("JS at theta=0.3:", js(p0, norm.pdf(xg, 0.3, s)), " at 0.1:", js(p0, norm.pdf(xg, 0.1, s)))
