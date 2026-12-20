"""Chapter 5: one-dimensional pictures of diffusion (all exact math).

ch05_smallsteps : the true reverse conditional q(x_{t-1} | x_t), computed by
                  Bayes' rule on a grid, for one big and one small forward
                  step from a bimodal distribution; dashed = Gaussian with the
                  same mean and variance.
ch05_river      : the marginal density q_t(x) of a 1D three-bump mixture
                  under the DDPM linear schedule (shading, normalised per
                  column), with forward trajectories (top) and reverse DDPM
                  trajectories driven by the exact optimal noise predictor
                  eps*(x, t) = -sqrt(1 - abar_t) d/dx log q_t(x) (bottom).
ch05_posterior  : (a) q(x_{t-1} | x_t, x0) as the product of two Gaussian
                  'opinions' (the 2-step example of the chapter);
                  (b) the weights on x0 and x_t in the posterior mean,
                  DDPM linear schedule.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch05_common import np, T, ALPHA, BETA, ABAR, abar  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")


def npdf(x, m, v):
    return np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


# ------------------------------------------------------------ small steps
def p0(x):
    return 0.5 * npdf(x, -1, 0.35 ** 2) + 0.5 * npdf(x, 1, 0.35 ** 2)


grid = np.linspace(-2.6, 2.6, 4001)
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95),
                        gridspec_kw=dict(wspace=0.28))
cols = [lm.BLUE, lm.ACCENT, lm.GOLD]
for ax, beta, xts, title in [(axs[0], 0.6, [-1.0, 0.0, 0.9], "(a) one big step, $\\beta=0.6$"),
                             (axs[1], 0.01, [-1.0, 0.0, 0.9], "(b) one small step, $\\beta=0.01$")]:
    a = 1 - beta
    ax.fill_between(grid, p0(grid) / p0(grid).max(), color=lm.GRAY, alpha=0.15, lw=0)
    for c, xt in zip(cols, xts):
        post = npdf(xt, np.sqrt(a) * grid, beta) * p0(grid)
        post /= np.trapezoid(post, grid)
        m = np.trapezoid(grid * post, grid)
        v = np.trapezoid((grid - m) ** 2 * post, grid)
        sc = 1.0 / post.max()
        ax.plot(grid, post * sc, color=c, lw=1.5)
        ax.plot(grid, npdf(grid, m, v) * sc, color=c, lw=0.9, ls=(0, (2.5, 1.8)))
        ax.plot([xt], [0.035], marker="^", color=c, ms=5, clip_on=False, zorder=6)
    ax.set_ylim(0, 1.12); ax.set_xlim(-2.4, 2.4)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$x_{t-1}$", labelpad=1)
    ax.set_title(title, fontsize=8.5, pad=3)
axs[0].text(-2.35, 1.0, "data", fontsize=7.5, color=lm.GRAY)
axs[0].annotate("bimodal:\nnot a\nGaussian", xy=(0.62, 0.62), xytext=(1.45, 0.7), fontsize=7.5,
                color=lm.ACCENT, arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=0.7))
axs[1].text(-2.35, 1.0, "markers: $x_t$", fontsize=7.5, color=lm.INK)
lm.save(fig, __file__, "ch05_smallsteps")

# ------------------------------------------------------------ river
PI = np.array([0.3, 0.45, 0.25]); MU = np.array([-1.3, 0.25, 1.45]); SD = np.array([0.13, 0.17, 0.11])


def qt(x, t):
    ab = abar(t)
    return sum(p * npdf(x, np.sqrt(ab) * m, ab * s * s + 1 - ab) for p, m, s in zip(PI, MU, SD))


def eps_star(x, t):
    ab = abar(t)
    comps = [p * npdf(x, np.sqrt(ab) * m, ab * s * s + 1 - ab) for p, m, s in zip(PI, MU, SD)]
    tot = sum(comps)
    dlog = sum(c * (-(x - np.sqrt(ab) * m) / (ab * s * s + 1 - ab)) for c, m, s in zip(comps, MU, SD)) / tot
    return -np.sqrt(1 - ab) * dlog


ys = np.linspace(-3, 3, 400)
tt = np.arange(0, T + 1, 4)
Z = np.stack([qt(ys, t) for t in tt], 1)
Z = Z / Z.max(0, keepdims=True)

rng = np.random.default_rng(25)
nf = 9
k = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
x0 = MU[k] + SD[k] * rng.standard_normal(nf)
fw = np.zeros((T + 1, nf)); fw[0] = x0
for t in range(1, T + 1):
    fw[t] = np.sqrt(ALPHA[t - 1]) * fw[t - 1] + np.sqrt(BETA[t - 1]) * rng.standard_normal(nf)
rv = np.zeros((T + 1, nf)); rv[T] = rng.standard_normal(nf)
for t in range(T, 0, -1):
    x = rv[t]
    e = eps_star(x, t)
    mean = (x - BETA[t - 1] / np.sqrt(1 - ABAR[t - 1]) * e) / np.sqrt(ALPHA[t - 1])
    rv[t - 1] = mean + (np.sqrt(BETA[t - 1]) * rng.standard_normal(nf) if t > 1 else 0)
kr = np.argmin(np.abs(rv[0][:, None] - MU[None, :]), 1)       # which bump each reverse path reached
MODE_COLS = [lm.BLUE, lm.INK, lm.PURPLE]

fig, axs = plt.subplots(2, 1, figsize=(lm.WIDTHS["wide"], 3.2), sharex=True,
                        gridspec_kw=dict(hspace=0.14))
cm = lm.cmap()
for ax, traj, kk, lab in [(axs[0], fw, k, "(a) forward: data $\\to$ noise"),
                          (axs[1], rv, kr, "(b) reverse: noise $\\to$ data")]:
    ax.imshow(Z, extent=[0, T, -3, 3], origin="lower", aspect="auto", cmap=cm, alpha=0.75,
              interpolation="bilinear")
    for j in range(nf):
        ax.plot(np.arange(T + 1), traj[:, j], color=MODE_COLS[kk[j]], lw=0.75, alpha=0.9)
        ax.plot([0], [traj[0, j]], "o", ms=3.2, color=MODE_COLS[kk[j]], zorder=5, clip_on=False)
    ax.set_ylim(-3, 3); ax.set_xlim(0, T)
    ax.set_ylabel("$x_t$", labelpad=2)
    ax.set_yticks([-2, 0, 2])
    ax.text(985, 2.4, lab, ha="right", fontsize=8.5, color=lm.INK,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
axs[1].set_xlabel("step $t$")
axs[0].annotate("", xy=(330, -2.5), xytext=(60, -2.5),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9))
axs[0].text(345, -2.5, "time runs this way", fontsize=7.5, va="center", color=lm.INK,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
axs[1].annotate("", xy=(670, -2.5), xytext=(940, -2.5),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9))
axs[1].text(655, -2.5, "time runs this way", fontsize=7.5, va="center", ha="right", color=lm.INK,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
lm.save(fig, __file__, "ch05_river")

# ------------------------------------------------------------ posterior
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.9),
                        gridspec_kw=dict(wspace=0.32, width_ratios=[1.15, 1]))
ax = axs[0]
a1, a2 = 0.81, 0.64
x0v, x2v = 1.0, 0.2
g = np.linspace(-1.6, 2.6, 800)
m1, v1 = np.sqrt(a1) * x0v, 1 - a1                # what x0 says
m2, v2 = x2v / np.sqrt(a2), (1 - a2) / a2         # what x_t says
vp = 1 / (1 / v1 + 1 / v2); mp = vp * (m1 / v1 + m2 / v2)
print("posterior", mp, vp)
ax.plot(g, npdf(g, m1, v1), color=lm.GREEN, lw=1.3)
ax.plot(g, npdf(g, m2, v2), color=lm.GRAY, lw=1.3)
ax.fill_between(g, npdf(g, mp, vp), color=lm.ACCENT, alpha=0.18, lw=0)
ax.plot(g, npdf(g, mp, vp), color=lm.ACCENT, lw=1.8)
ax.text(1.5, 0.42, "what $x_0$\nsays:\nmean 0.90", color=lm.GREEN, fontsize=7.5)
ax.text(-1.55, npdf(m2, m2, v2) * 1.12, "what $x_2$ says:\nmean 0.25", color=lm.GRAY, fontsize=7.5)
ax.text(mp + 0.25, npdf(mp, mp, vp) * 1.0, "product:\nmean 0.74", color=lm.ACCENT,
        fontsize=7.5)
for xv, c in [(m1, lm.GREEN), (m2, lm.GRAY), (mp, lm.ACCENT)]:
    ax.axvline(xv, color=c, lw=0.6, ls=":", ymax=0.96)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("$x_1$", labelpad=1); ax.set_xlim(-1.6, 2.6); ax.set_ylim(0, 1.25)
ax.set_xticks([-1, 0, 1, 2])
ax.set_title("(a) two opinions, multiplied", fontsize=8.5, pad=3)

ax = axs[1]
t = np.arange(1, T + 1)
abm = abar(t - 1); abt = abar(t)
c0 = np.sqrt(abm) * BETA / (1 - abt)
ct = np.sqrt(ALPHA) * (1 - abm) / (1 - abt)
ax.plot(t, c0, color=lm.GREEN, lw=1.6)
ax.plot(t, ct, color=lm.GRAY, lw=1.6)
ax.set_xscale("log"); ax.set_xlim(1, T); ax.set_ylim(-0.03, 1.12)
ax.set_xlabel("step $t$ (log scale)", labelpad=1)
ax.text(12, 0.16, "weight on $\\mathbf{x}_0$", color=lm.GREEN, fontsize=7.5)
ax.text(12, 0.78, "weight on $\\mathbf{x}_t$", color=lm.GRAY, fontsize=7.5)
ax.set_yticks([0, 0.5, 1])
ax.set_title("(b) the posterior mean's recipe", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch05_posterior")
