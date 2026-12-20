"""Chapter 5: a linear self-attention layer learns to do gradient descent.
In-context linear regression: w ~ N(0, I_D), x_i ~ N(0, I_D),
y_i = w.x_i + noise (variance s2).  The layer predicts
    yhat_q = x_q^T Gamma h,   h = (1/k) sum_i y_i x_i,
which is one gradient-descent step from w = 0 when Gamma = eta I.
Figure ch05_gamma: train Gamma by SGD from a random start (k = 16) and watch
it become a scaled identity, Gamma* = I / (1 + (D + 1 + s2)/k).
Figure ch05_icl_error: test error vs. number of in-context examples for the
trained one-step layer, T steps of GD (step size tuned per k), and the
Bayes-optimal posterior mean.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(5)
D, S2 = 8, 0.25


def c_opt(k):
    return 1.0 / (1.0 + (D + 1 + S2) / k)


def tasks(B, k):
    w = rng.standard_normal((B, D))
    X = rng.standard_normal((B, k, D))
    y = np.einsum("bkd,bd->bk", X, w) + np.sqrt(S2) * rng.standard_normal((B, k))
    xq = rng.standard_normal((B, D))
    yq = xq @ np.ones(D) * 0 + np.einsum("bd,bd->b", xq, w) + np.sqrt(S2) * rng.standard_normal(B)
    return w, X, y, xq, yq


# ---------------- training run (k = 16) ----------------
K = 16
G = 0.35 * rng.standard_normal((D, D))
lr, B, steps = 0.004, 256, 3000
snaps = {0: G.copy()}
loss_hist = []
for t in range(1, steps + 1):
    w, X, y, xq, yq = tasks(B, K)
    h = np.einsum("bk,bkd->bd", y, X) / K
    pred = np.einsum("bi,ij,bj->b", xq, G, h)
    r = pred - yq
    loss_hist.append(np.mean(r ** 2))
    grad = 2 * np.einsum("b,bi,bj->ij", r, xq, h) / B
    G -= lr * grad
    if t in (30, 200, steps):
        snaps[t] = G.copy()
loss_hist = np.array(loss_hist)
print("final diag", np.diag(G).mean(), "offdiag sd", (G - np.diag(np.diag(G))).std(), "theory", c_opt(K))
best = D * (1 - c_opt(K)) + S2
print("theory best loss", best, "final smoothed", loss_hist[-200:].mean())

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.15))
gs = GridSpec(2, 4, height_ratios=[1, 1.05], hspace=0.62, wspace=0.12, figure=fig)
vmax = 1.0
for j, t in enumerate(sorted(snaps)):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(snaps[t], cmap=lm.cmap("diverging"), vmin=-vmax, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#CCCCCC"); sp.set_linewidth(0.5)
    ax.set_title(f"step {t}", fontsize=8, pad=3)
    if t == steps:
        ax.text(D / 2 - 0.5, D + 1.0, f"diagonal $\\approx{np.diag(snaps[t]).mean():.2f}$",
                ha="center", va="top", fontsize=7, color=lm.INK)
cax = fig.add_axes([0.92, 0.585, 0.012, 0.25])
cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.4)

ax = fig.add_subplot(gs[1, :])
sm = np.empty_like(loss_hist); m = loss_hist[0]
for i, v in enumerate(loss_hist):
    beta = min(0.95, i / (i + 1.0))
    m = beta * m + (1 - beta) * v; sm[i] = m
ax.plot(np.arange(1, steps + 1), loss_hist, color=A, alpha=0.18, lw=0.6)
ax.plot(np.arange(1, steps + 1), sm, color=A, lw=1.5)
ax.axhline(best, color=lm.CORAL, lw=0.9, ls=(0, (3, 2)))
ax.text(1.3, best * 0.93, "best possible for one step of gradient descent",
        color=lm.CORAL, fontsize=7, ha="left", va="top")
ax.axhline(D + S2, color=lm.GRAY, lw=0.8, ls=":")
ax.text(steps * 0.98, (D + S2) * 1.12, "always guess 0", color=lm.GRAY, fontsize=7, ha="right", va="bottom")
for t in sorted(snaps):
    if t > 0:
        ax.axvline(t, color="#CCCCCC", lw=0.5, zorder=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, steps); ax.set_ylim(1.8, 60)
ax.set_xlabel("training step (each step: 256 fresh regression tasks)", labelpad=1)
ax.set_ylabel("squared error\non the query", labelpad=2)
ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels(["2", "5", "10", "20", "50"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
lm.save(fig, __file__, "ch05_gamma")

# ---------------- error vs number of examples ----------------
ks = np.arange(1, 41)
Btest = 4000


def gd_err(X, y, w, T, eta):
    k = X.shape[1]
    wt = np.zeros((X.shape[0], D))
    for _ in range(T):
        r = np.einsum("bkd,bd->bk", X, wt) - y
        wt = wt - eta * np.einsum("bk,bkd->bd", r, X) / k
    return np.mean(np.sum((w - wt) ** 2, 1))


res = {"lsa_sim": [], "lsa_th": [], "gd3": [], "gd10": [], "bayes": []}
for k in ks:
    w, X, y, xq, yq = tasks(Btest, k)
    h = np.einsum("bk,bkd->bd", y, X) / k
    res["lsa_sim"].append(np.mean(np.sum((w - c_opt(k) * h) ** 2, 1)))
    res["lsa_th"].append(D * (1 - c_opt(k)))
    for T, key in [(3, "gd3"), (10, "gd10")]:
        etas = np.linspace(0.02, 1.5, 38)
        errs = [gd_err(X, y, w, T, e) for e in etas]
        res[key].append(min(errs))
    XtX = np.einsum("bki,bkj->bij", X, X) + S2 * np.eye(D)
    wp = np.linalg.solve(XtX, np.einsum("bkd,bk->bd", X, y)[..., None])[..., 0]
    res["bayes"].append(np.mean(np.sum((w - wp) ** 2, 1)))
res = {k: np.array(v) / D for k, v in res.items()}
for k in [1, 4, 8, 16, 40]:
    print(k, {n: round(float(v[k - 1]), 3) for n, v in res.items()})

fig, ax = lm.figure("text", aspect=0.58)
ax.axhline(1.0, color=lm.GRAY, lw=0.8, ls=":")
ax.text(40, 1.03, "no examples used: guess 0", color=lm.GRAY, fontsize=7, ha="right", va="bottom")
ax.plot(ks, res["lsa_th"], color=A, lw=1.7)
ax.plot(ks, res["lsa_sim"], "o", color=A, ms=2.4)
ax.plot(ks, res["gd3"], color=lm.PURPLE, lw=1.4, ls=(0, (4, 1.5)))
ax.plot(ks, res["gd10"], color=lm.BLUE, lw=1.4, ls=(0, (1.5, 1.2)))
ax.plot(ks, res["bayes"], color=lm.CORAL, lw=1.7)
ax.axvline(D, color="#DDDDDD", lw=0.6, zorder=0)
ax.text(D + 0.4, 1.12, f"$k=D={D}$", fontsize=7, color=lm.GRAY)
ax.text(22, 0.46, "trained attention layer\n(one gradient step)", color=A, fontsize=7.2, ha="left", va="bottom")
lm.annotate(ax, "3 steps", xy=(27, res["gd3"][26]), xytext=(31, 0.11), color=lm.PURPLE)
lm.annotate(ax, "10 steps", xy=(15, res["gd10"][14]), xytext=(17.5, 0.2), color=lm.BLUE)
lm.annotate(ax, "Bayes-optimal (posterior mean)", xy=(7, res["bayes"][6]), xytext=(10.5, 0.72), color=lm.CORAL)
ax.set_xlim(0, 40.5); ax.set_ylim(0, 1.2)
ax.set_xlabel("in-context examples, $k$", labelpad=1)
ax.set_ylabel("error on the query\n(relative to guessing 0)", labelpad=2)
lm.save(fig, __file__, "ch05_icl_error")
