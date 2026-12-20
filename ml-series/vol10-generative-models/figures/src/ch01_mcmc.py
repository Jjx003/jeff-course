"""Chapter 1: having a density is not the same as being able to sample
(Figure ch01_mcmc).

Unnormalised target p~(x) = exp(-E(x)) on R^2: an equal mixture of two
round Gaussian bumps (sd 0.55) centred at (-3, 0) and (3, 0).
Random-walk Metropolis (Gaussian proposals, sd 0.5), started at the left
bump, run for 20,000 steps (seeded).  (a) the target with the first 1,000
steps of the chain; (b) the chain's first coordinate over all 20,000 steps.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
M = np.array([[-3.0, 0.0], [3.0, 0.0]]); SD = 0.55


def ptilde(X):
    X = np.atleast_2d(X)
    return sum(np.exp(-((X - m) ** 2).sum(-1) / (2 * SD ** 2)) for m in M)


rng = np.random.default_rng(5)
T = 20000
x = np.array([-3.0, 0.0]); chain = np.empty((T, 2)); acc = 0
for t in range(T):
    prop = x + rng.normal(0, 0.5, 2)
    if rng.random() < ptilde(prop)[0] / ptilde(x)[0]:
        x = prop; acc += 1
    chain[t] = x
print("acceptance", acc / T, "max x1", chain[:, 0].max(), "fraction right", (chain[:, 0] > 0).mean())

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.0),
                        gridspec_kw=dict(width_ratios=[1.5, 1.2], wspace=0.22))
ax = axs[0]
xs = np.linspace(-5, 5, 300); ys = np.linspace(-2.3, 2.3, 140)
G = np.stack(np.meshgrid(xs, ys), -1)
P = ptilde(G.reshape(-1, 2)).reshape(G.shape[:2])
lev = np.linspace(0.04, 1.0, 9)
ax.contourf(xs, ys, P, levels=lev, cmap=lm.cmap(), alpha=0.85, extend="max")
c = chain[:1000]
ax.plot(c[:, 0], c[:, 1], color=lm.INK, lw=0.4, alpha=0.55)
ax.plot(*c[0], "o", ms=3.5, color=lm.INK)
ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-2.3, 2.3)
ax.set_xticks([-3, 0, 3]); ax.set_yticks([])
ax.set_xlabel("$x_1$", labelpad=0)
ax.text(3.0, -2.15, "never visited", ha="center", fontsize=7.5, color=lm.ACCENT)
ax.text(-3.0, -2.15, "first 1,000 steps", ha="center", fontsize=7.5, color=lm.INK)
ax.set_title("(a) target $\\tilde p(\\mathbf{x})$ and the chain", fontsize=8.5, loc="left", pad=3)

ax = axs[1]; ax.set_box_aspect(0.46 * 1.5 / 1.2)
ax.axhspan(1.0, 4.2, color=lm.ACCENT, alpha=0.07, lw=0)
ax.plot(np.arange(T), chain[:, 0], color=lm.INK, lw=0.3)
ax.set_ylim(-4.2, 4.2); ax.set_xlim(0, T)
ax.set_yticks([-3, 0, 3])
ax.set_xlabel("Metropolis step", labelpad=1); ax.set_ylabel("$x_1$", labelpad=0)
ax.text(T * 0.5, 3.05, "right bump: half of the probability", ha="center", fontsize=7.5, color=lm.ACCENT)
ax.set_xticks([0, 5000, 10000, 15000, 20000]); ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
ax.set_title("(b) first coordinate over 20,000 steps", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch01_mcmc")
