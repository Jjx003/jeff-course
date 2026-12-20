"""Chapter 6, figure ch06_fmpaths: flow matching's straight conditional paths
versus the curved marginal paths they average into (1D, exact).

Data p_0: 0.5 N(-1.5, 0.2^2) + 0.5 N(1.5, 0.2^2); noise p_1 = N(0, 1);
path x_t = (1 - t) x_0 + t eps.  Background: exact marginal p_t.
(a) 40 random pairs (x_0, eps) joined by straight lines: they cross.
(b) trajectories of the exact marginal velocity v(x, t) = E[eps - x_0 | x_t = x]
    (Euler, 1,000 steps from t = 1 to 0): they never cross.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M = Mixture([0.5, 0.5], [[-1.5], [1.5]], [0.2 ** 2] * 2)
XL = 3.0
tg = np.linspace(0, 1, 300)
xg = np.linspace(-XL, XL, 300)
D = np.array([np.exp(M.logpdf(xg[:, None], 1 - t, t + 1e-9)) for t in tg]).T
D = (D / np.percentile(D, 99.5)).clip(0, 1) ** 0.6

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), sharey=True,
                        gridspec_kw=dict(wspace=0.07))
for ax in axs:
    ax.imshow(D, origin="lower", extent=[0, 1, -XL, XL], aspect="auto", cmap=lm.cmap(), alpha=0.8)
    ax.set_xlabel("$t$   (data $\\to$ noise)", labelpad=1)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
axs[0].set_ylabel("$x$", labelpad=1)

rng = np.random.default_rng(3)
x0 = M.sample(40, rng)[:, 0]
e = rng.standard_normal(40)
for a, b in zip(x0, e):
    axs[0].plot([0, 1], [a, b], color=lm.INK, lw=0.5, alpha=0.75)
axs[0].plot(np.zeros(40), x0, "o", ms=1.8, color=lm.INK)
axs[0].plot(np.ones(40), e, "o", ms=1.8, color=lm.INK)
axs[0].set_title("(a) conditional paths cross", fontsize=8.5, pad=3)

NT = 1000
x = np.linspace(-2.6, 2.6, 28)
path = [x.copy()]
for i in range(NT, 0, -1):
    t = i / NT
    v = M.velocity(x[:, None], 1 - t, t, -1.0, 1.0)[:, 0]
    x = x - v / NT
    path.append(x.copy())
path = np.array(path[::-1])
ts = np.linspace(0, 1, NT + 1)
for p in path.T:
    axs[1].plot(ts, p, color=lm.BLUE, lw=0.8)
axs[1].plot(np.ones(28), path[-1], "o", ms=1.8, color=lm.BLUE)
axs[1].set_title("(b) marginal paths never cross", fontsize=8.5, pad=3)
axs[0].set_ylim(-XL, XL)
lm.save(fig, __file__, "ch06_fmpaths")
