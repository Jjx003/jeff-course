"""Ch06: the score-function (log-derivative) gradient estimate, one batch.

Continuous one-step task: action a in R, reward r(a) = 4 exp(-(a-2)^2/8).
Gaussian policy N(mu, sigma^2) with mu = 0, sigma = 1. The gradient of
J(mu) = E[r(a)] w.r.t. mu is E[r(a) (a - mu)/sigma^2]; we estimate it from
12 seeded samples and compare with the exact value (numerical quadrature).
(a) reward curve, policy, samples, and the policy after one step;
(b) each sample's contribution r(a_i)(a_i - mu)/sigma^2 and their average.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

mu, sig, n, step = 0.0, 1.0, 12, 0.5
r = lambda a: 4 * np.exp(-(a - 2) ** 2 / 8)
dens = lambda a, m: np.exp(-(a - m) ** 2 / (2 * sig ** 2)) / np.sqrt(2 * np.pi * sig ** 2)
grid = np.linspace(-6, 8, 200001)
dg = grid[1] - grid[0]
J = np.sum(r(grid) * dens(grid, mu)) * dg
g_true = np.sum(r(grid) * (grid - mu) / sig ** 2 * dens(grid, mu)) * dg
# closed form: E[r] for Gaussian * Gaussian bump
J_cf = 4 * np.sqrt(4 / (4 + sig ** 2)) * np.exp(-(mu - 2) ** 2 / (2 * (4 + sig ** 2)))
g_cf = J_cf * (2 - mu) / (4 + sig ** 2)
assert abs(J - J_cf) < 1e-6 and abs(g_true - g_cf) < 1e-6
rng = np.random.default_rng(5)
a = np.sort(mu + sig * rng.normal(size=n))
c = r(a) * (a - mu) / sig ** 2
g_hat = c.mean()
print(f"J = {J:.4f}, exact dJ/dmu = {g_true:.4f}, estimate from {n} samples = {g_hat:.4f}")
print("samples", a.round(2)); print("contrib", c.round(2))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55))
fig.subplots_adjust(wspace=0.28)
x = np.linspace(-3.5, 4.5, 600)
a1.plot(x, r(x), color=lm.GOLD, lw=1.6)
a1.text(2.9, 3.9, "reward $r(a)$", color=lm.GOLD, fontsize=8)
scale = 6.0
a1.fill_between(x, scale * dens(x, mu), color=lm.ACCENT, alpha=0.13, lw=0)
a1.plot(x, scale * dens(x, mu), color=lm.ACCENT, lw=1.4)
a1.plot(x, scale * dens(x, mu + step * g_hat), color=lm.ACCENT, lw=1.1, ls=(0, (3, 2)))
a1.text(-3.3, 2.15, "policy\n$\\pi(a)$", color=lm.ACCENT, fontsize=8)
lm.annotate(a1, "after one\nstep", xy=(mu + step * g_hat + 0.9, 1.6), xytext=(2.3, 0.75),
            color=lm.ACCENT)
for ai in a:
    a1.plot([ai, ai], [0, r(ai)], color=lm.CORAL, lw=0.8, alpha=0.8)
a1.plot(a, r(a), "o", color=lm.CORAL, ms=3.2, zorder=5)
a1.plot(a, np.zeros_like(a), "|", color=lm.CORAL, ms=6, mew=1.0)
a1.axvline(mu, color="#999999", lw=0.6, ls=(0, (2, 2)))
a1.text(mu + 0.08, 4.25, "$\\mu$", color="#666666", fontsize=8)
a1.set_xlim(-3.5, 4.5); a1.set_ylim(0, 4.5)
a1.set_xlabel("action $a$"); a1.set_yticks([0, 2, 4])
a1.set_title("(a) twelve tries and their rewards", fontsize=8.5, loc="left")

a2.axhline(0, color="#999999", lw=0.6)
cols = [lm.ACCENT if ci > 0 else lm.CORAL for ci in c]
a2.bar(a, c, width=0.11, color=cols, alpha=0.85)
xs = np.linspace(-3.5, 4.5, 200)
a2.plot(xs, (xs - mu) / sig ** 2, color="#AAAAAA", lw=0.9, ls=(0, (3, 2)))
a2.text(-3.3, -3.45, "score $(a-\\mu)/\\sigma^2$", color="#888888", fontsize=7.5)
a2.axhline(g_hat, color=lm.ACCENT, lw=1.2)
a2.axhline(g_true, color=lm.INK, lw=0.9, ls=(0, (1, 1.5)))
a2.text(4.4, g_hat - 0.15, f"estimate {g_hat:.2f}", color=lm.ACCENT, fontsize=7.5, ha="right",
        va="top")
a2.text(4.4, g_true + 0.15, f"exact {g_true:.2f}", color=lm.INK, fontsize=7.5, ha="right", va="bottom")
lm.annotate(a2, "high reward, right of $\\mu$:\npushes $\\mu$ right", xy=(a[-2], c[-2]),
            xytext=(-3.3, 4.6), color=lm.ACCENT)
lm.annotate(a2, "low reward, left of $\\mu$:\npushes $\\mu$ left", xy=(a[1], c[1]),
            xytext=(0.2, -2.9), color=lm.CORAL)
a2.set_xlim(-3.5, 4.5); a2.set_ylim(-3.6, 7.0)
a2.set_xlabel("action $a$")
a2.set_ylabel("$r(a)\\,(a-\\mu)/\\sigma^2$")
a2.set_title("(b) each try's vote for moving $\\mu$", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_logderiv")
