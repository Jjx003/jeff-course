"""Ch 8: a judge that likes long answers, and length-controlled win rates.

Synthetic simulation. Six models are compared with a fixed baseline by a
judge whose log-odds of preferring the model's answer are
theta_m + gamma * dl, where theta_m is the model's real quality advantage,
dl is the length difference (model minus baseline, in standard deviations)
and gamma = 0.8 is the judge's length bias. For model m, dl ~ N(v_m, 1)
over 1,000 prompts. We fit theta_m (per model) and a shared gamma by
logistic regression (Newton's method) and report the length-controlled win
rate sigma(theta_hat_m), the predicted win rate at equal length.
(a) Model C (theta = 0, v = 1.5): binned win rates vs dl, the fitted curve.
(b) Raw vs length-controlled win rate for all six models; ticks mark the
true sigma(theta_m).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(5)
names = ["A", "B", "C", "D", "E", "F"]
theta = np.array([0.6, 0.3, 0.0, -0.3, 0.9, -0.6])
v = np.array([-0.5, 0.0, 1.5, 2.0, 0.5, -1.0])
desc = ["concise, good", "average length", "verbose", "very verbose, weak", "best", "terse, weak"]
gam, n = 0.8, 1000
M = len(names)
dl = rng.normal(v[:, None], 1.0, (M, n))
win = rng.random((M, n)) < sig(theta[:, None] + gam * dl)

# design: one-hot model indicators + length column
X = np.zeros((M * n, M + 1)); y = win.ravel().astype(float)
for m in range(M):
    X[m * n:(m + 1) * n, m] = 1
X[:, M] = dl.ravel()
w = np.zeros(M + 1)
for _ in range(30):
    p = sig(X @ w)
    g = X.T @ (y - p); H = (X * (p * (1 - p))[:, None]).T @ X
    w += np.linalg.solve(H, g)
th_hat, g_hat = w[:M], w[M]
raw = win.mean(1); lc = sig(th_hat)
print("gamma_hat %.3f" % g_hat)
for i in range(M):
    print(names[i], "raw %.3f lc %.3f true %.3f" % (raw[i], lc[i], sig(theta[i])))

fig, (a1, a2) = lm.figure("wide", aspect=0.42, ncols=2,
                          gridspec_kw=dict(wspace=0.62, width_ratios=[1, 1.0]))
m = 2
edges = np.arange(-1.0, 4.01, 0.5)
mid = 0.5 * (edges[1:] + edges[:-1])
idx = np.digitize(dl[m], edges) - 1
br = [win[m][idx == j].mean() if (idx == j).sum() > 15 else np.nan for j in range(len(mid))]
xx = np.linspace(-1.2, 4.2, 200)
a1.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
a1.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
a1.plot(xx, sig(th_hat[m] + g_hat * xx), color=lm.ACCENT, lw=1.8)
a1.plot(mid, br, "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
a1.plot(0, lc[m], "D", ms=5, color=lm.GREEN, mec="white", mew=0.7, zorder=5)
lm.annotate(a1, "length-controlled:\n%.2f at equal length" % lc[m], xy=(0, lc[m]),
            xytext=(1.75, 0.30), color=lm.GREEN)
a1.axvline(v[m], color=lm.CORAL, lw=0.9, ls=(0, (3, 2)))
a1.text(v[m] + 0.08, 0.04, "its typical length gap", color=lm.CORAL, fontsize=7.3)
a1.text(-1.1, 0.93, "raw win rate %.2f" % raw[m], color=lm.CORAL, fontsize=7.6, va="top",
        bbox=dict(fc="white", ec="none", pad=0.6), zorder=3)
a1.set_xlim(-1.2, 4.2); a1.set_ylim(0, 1)
a1.set_xlabel("length difference (s.d.), model minus baseline")
a1.set_ylabel("P(judge prefers the model)")
a1.set_title("(a) model C: same quality, longer answers", loc="left", fontsize=8.5)

order = np.argsort(lc)
for r, i in enumerate(order):
    a2.plot([raw[i], lc[i]], [r, r], color="#CCCCCC", lw=2.2, zorder=1, solid_capstyle="butt")
    a2.plot(raw[i], r, "o", ms=5.5, color=lm.CORAL, mec="white", mew=0.7, zorder=3)
    a2.plot(lc[i], r, "D", ms=5, color=lm.GREEN, mec="white", mew=0.7, zorder=3)
    a2.plot([sig(theta[i])] * 2, [r - 0.28, r + 0.28], color=lm.INK, lw=0.9, zorder=2)
a2.set_yticks(range(M))
a2.set_yticklabels(["%s: %s" % (names[i], desc[i]) for i in order], fontsize=7.6)
a2.axvline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
a2.set_xlim(0.1, 1.0); a2.set_ylim(-0.6, M - 0.1)
a2.plot(0.14, M - 0.33, "o", ms=4.5, color=lm.CORAL, mec="white", mew=0.6, clip_on=False)
a2.text(0.165, M - 0.33, "raw", color=lm.CORAL, fontsize=7.6, va="center")
a2.plot(0.29, M - 0.33, "D", ms=4, color=lm.GREEN, mec="white", mew=0.6, clip_on=False)
a2.text(0.315, M - 0.33, "length-controlled", color=lm.GREEN, fontsize=7.6, va="center")
a2.plot([0.75] * 2, [M - 0.48, M - 0.18], color=lm.INK, lw=0.9, clip_on=False)
a2.text(0.77, M - 0.33, "truth", color=lm.INK, fontsize=7.6, va="center")
a2.set_xlabel("win rate against the baseline")
a2.set_title("(b) re-ranking six models", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_length")
