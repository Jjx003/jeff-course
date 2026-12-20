"""Chapter 6, figure ch06_sde: the forward SDE, the reverse SDE and the
probability-flow ODE share the same marginals.

Data: 1D mixture 0.3 N(-1.3, 0.15^2) + 0.45 N(0.2, 0.2^2) + 0.25 N(1.5, 0.12^2).
Forward process: VP SDE dx = -1/2 beta(t) x dt + sqrt(beta(t)) dw on [0, 1],
beta(t) = 0.1 + 19.9 t.  Background: the exact marginal densities p_t(x).
(a) forward SDE paths from data (Euler-Maruyama, 1,000 steps);
(b) reverse SDE paths from N(0, 1) using the exact score;
(c) probability-flow ODE paths from N(0, 1) using the exact score.
Right margin of (b) and (c): histograms of 20,000 final samples vs p_0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture, beta, vp_alpha, vp_sigma  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
M = Mixture([0.3, 0.45, 0.25], [[-1.3], [0.2], [1.5]], [0.15 ** 2, 0.2 ** 2, 0.12 ** 2])
NT = 1000
ts = np.linspace(0, 1, NT + 1)
dt = 1.0 / NT
XL = 3.0

# background heat map of p_t(x)
tg = np.linspace(0, 1, 300)
xg = np.linspace(-XL, XL, 300)
D = np.array([np.exp(M.logpdf(xg[:, None], vp_alpha(t), vp_sigma(t) + 1e-9)) for t in tg]).T
D = (D / np.percentile(D, 99.5)).clip(0, 1) ** 0.6     # global scaling, gamma for visibility


def forward(x, rng):
    path = [x.copy()]
    for i in range(NT):
        t = ts[i]
        b = beta(t)
        x = x - 0.5 * b * x * dt + np.sqrt(b * dt) * rng.standard_normal(x.shape)
        path.append(x.copy())
    return np.array(path)


def backward(x, rng=None):
    """From t = 1 to t = 0. rng=None -> probability-flow ODE (Euler)."""
    path = [x.copy()]
    for i in range(NT, 0, -1):
        t = ts[i]
        b = beta(t)
        s = M.score(x[:, None], vp_alpha(t), vp_sigma(t))[:, 0]
        if rng is None:
            x = x + (0.5 * b * x + 0.5 * b * s) * dt
        else:
            x = x + (0.5 * b * x + b * s) * dt + np.sqrt(b * dt) * rng.standard_normal(x.shape)
        path.append(x.copy())
    return np.array(path[::-1])      # index i <-> time ts[i]


rng = np.random.default_rng(7)
x0 = M.sample(7, rng)[:, 0]
fw = forward(x0, rng)
xT = np.linspace(-1.8, 1.8, 6) + 0.05 * rng.standard_normal(6)
rv = backward(xT, np.random.default_rng(8))
xTo = np.linspace(-2.6, 2.6, 26)
od = backward(xTo)

# histograms of final samples
big = np.random.default_rng(9).standard_normal(20000)
fin_sde = backward(big, np.random.default_rng(10))[0]
fin_ode = backward(big)[0]
print("SDE final mean/std", fin_sde.mean(), fin_sde.std(), " ODE", fin_ode.mean(), fin_ode.std())
ref = M.sample(200000, np.random.default_rng(1))[:, 0]
print("data mean/std", ref.mean(), ref.std())

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.05))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.22, 1, 0.22], wspace=0.13)
ax_f = fig.add_subplot(gs[0])
ax_r = fig.add_subplot(gs[1], sharey=ax_f)
ax_rh = fig.add_subplot(gs[2], sharey=ax_f)
ax_o = fig.add_subplot(gs[3], sharey=ax_f)
ax_oh = fig.add_subplot(gs[4], sharey=ax_f)
for ax in (ax_f, ax_r, ax_o):
    ax.imshow(D, origin="lower", extent=[0, 1, -XL, XL], aspect="auto", cmap=lm.cmap(), alpha=0.85)
    ax.set_xlabel("$t$", labelpad=1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
ax_f.set_ylabel("$x$", labelpad=1)
for ax in (ax_r, ax_o, ax_rh, ax_oh):
    plt.setp(ax.get_yticklabels(), visible=False)
for p in fw.T:
    ax_f.plot(ts, p, color=lm.INK, lw=0.4, alpha=0.75)
ax_f.plot(np.zeros_like(x0), x0, "o", ms=2.3, color=lm.INK)
for p in rv.T:
    ax_r.plot(ts, p, color=lm.CORAL, lw=0.4, alpha=0.95)
ax_r.plot(np.ones_like(xT), xT, "o", ms=2.3, color=lm.CORAL)
for p in od.T:
    ax_o.plot(ts, p, color=lm.BLUE, lw=0.7, alpha=0.95)
ax_o.plot(np.ones_like(xTo), xTo, "o", ms=2.0, color=lm.BLUE)
ax_f.set_title("(a) forward SDE", fontsize=8.5, pad=3)
ax_r.set_title("(b) reverse SDE", fontsize=8.5, pad=3)
ax_o.set_title("(c) probability-flow ODE", fontsize=8.5, pad=3)
bins = np.linspace(-XL, XL, 90)
xs = np.linspace(-XL, XL, 500)
p0 = np.exp(M.logpdf(xs[:, None]))
for ax, fin, c in [(ax_rh, fin_sde, lm.CORAL), (ax_oh, fin_ode, lm.BLUE)]:
    ax.hist(fin, bins=bins, density=True, orientation="horizontal", color=c, alpha=0.5, lw=0)
    ax.plot(p0, xs, color=lm.ACCENT, lw=0.9)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, p0.max() * 1.1)
ax_rh.set_title(r"$t=0$", fontsize=7.5, pad=3)
ax_oh.set_title(r"$t=0$", fontsize=7.5, pad=3)
ax_f.set_ylim(-XL, XL)
lm.save(fig, __file__, "ch06_sde")
