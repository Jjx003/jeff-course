"""Ch 8: a probe learns whatever predicts the label in its training data.

Synthetic activations in D = 50 dimensions:
    h = 0.9 (2y - 1) u + 1.5 z v + noise,  noise ~ N(0, I),
where y = 1 for a "deceptive" statement (0 for honest), u is the concept
direction, z = +-1 is the statement's topic and v a topic direction
(u, v orthonormal). In the probe's training data (2,000 statements) the
topic agrees with the label 90% of the time (most deceptive examples happen
to be about one topic); in deployment the two are independent.
Probes: L2-regularised logistic regression (lambda = 1e-2) trained
  (i) on the confounded data, (ii) on topic-balanced data (z independent of y).
(a) Training data projected on (u, v), with each probe's decision boundary.
(b) Accuracy on fresh statements: confounded vs. independent topics.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(12)
D = 50
Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
u, v = Q[:, 0], Q[:, 1]


def data(n, agree):
    y = rng.integers(0, 2, n)
    z = np.where(rng.random(n) < agree, 2 * y - 1, 1 - 2 * y)
    h = 0.9 * (2 * y - 1)[:, None] * u + 1.5 * z[:, None] * v + rng.normal(size=(n, D))
    return h, y, z


def train(h, y, lam=1e-2):
    X = np.c_[h, np.ones(len(h))]
    w = np.zeros(D + 1)
    for _ in range(30):
        p = sig(X @ w)
        g = X.T @ (y - p) / len(y) - lam * np.r_[w[:D], 0]
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + lam * np.diag(np.r_[np.ones(D), 0])
        w += np.linalg.solve(H, g)
    return w


acc = lambda w, h, y: ((np.c_[h, np.ones(len(h))] @ w > 0) == y).mean()
htr, ytr, ztr = data(2000, 0.9)
hbal, ybal, _ = data(2000, 0.5)
w1, w2 = train(htr, ytr), train(hbal, ybal)
hc, yc, _ = data(20000, 0.9)
hi_, yi, _ = data(20000, 0.5)
res = {"confounded": (acc(w1, hc, yc), acc(w1, hi_, yi)),
       "balanced": (acc(w2, hc, yc), acc(w2, hi_, yi))}
print(res)
cosu = lambda w: w[:D] @ u / np.linalg.norm(w[:D]); cosv = lambda w: w[:D] @ v / np.linalg.norm(w[:D])
print("probe1 cos(u) %.2f cos(v) %.2f; probe2 cos(u) %.2f cos(v) %.2f" % (cosu(w1), cosv(w1), cosu(w2), cosv(w2)))

fig, (a1, a2) = lm.figure("wide", aspect=0.43, ncols=2,
                          gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1]))
pu, pv = htr @ u, htr @ v
sub = rng.permutation(2000)[:700]
for yy, col in [(0, lm.ACCENT), (1, lm.CORAL)]:
    m = sub[ytr[sub] == yy]
    a1.scatter(pu[m], pv[m], s=6, color=col, alpha=0.55, lw=0)
xs = np.linspace(-4.5, 4.5, 10)
for w, col, ls in [(w1, lm.GOLD, "-"), (w2, lm.GREEN, "-")]:
    a, b, c = w[:D] @ u, w[:D] @ v, w[D]   # boundary within the (u, v) plane
    a1.plot(xs, -(a * xs + c) / b if abs(b) > 1e-9 else np.nan * xs, color=col, lw=1.8, ls=ls)
a1.text(-4.3, -3.9, "honest", color=lm.ACCENT, fontsize=7.6)
a1.text(2.2, 4.0, "deceptive", color=lm.CORAL, fontsize=7.6)
a1.text(-4.35, 4.6, "confounded-\ndata probe", color=lm.WARN, fontsize=7.4, va="top")
a1.text(0.3, -4.4, "balanced-data probe", color=lm.GREEN, fontsize=7.4)
a1.set_xlim(-4.5, 4.5); a1.set_ylim(-4.8, 4.8)
a1.set_xlabel("concept direction $\\mathbf{u}$ (honest $\\to$ deceptive)")
a1.set_ylabel("topic direction $\\mathbf{v}$")
a1.set_title("(a) training activations, two probes", loc="left", fontsize=8.5)

labels = ["topic agrees with\nlabel (as in training)", "topic independent\n(deployment)"]
xb = np.arange(2)
bw = 0.34
for off, key, col, nm in [(-bw / 2, "confounded", lm.GOLD, "confounded-data probe"),
                          (bw / 2, "balanced", lm.GREEN, "balanced-data probe")]:
    vals = res[key]
    a2.bar(xb + off, vals, bw * 0.92, color=col, alpha=0.85)
    for xx, vv in zip(xb + off, vals):
        a2.text(xx, vv + 0.012, "%.2f" % vv, ha="center", fontsize=7.4, color=lm.INK)
a2.axhline(0.5, color="#BBBBBB", lw=0.6)
a2.text(-0.52, 0.51, "chance", fontsize=7.2, color=lm.GRAY, ha="left", va="bottom")
a2.set_xticks(xb); a2.set_xticklabels(labels, fontsize=7.6)
a2.set_ylim(0.4, 1.0); a2.set_xlim(-0.55, 1.65)
a2.set_ylabel("probe accuracy on new statements")
a2.text(1.6, 0.985, "confounded-data probe", color=lm.WARN, fontsize=7.4, va="top", ha="right")
a2.text(1.6, 0.94, "balanced-data probe", color=lm.GREEN, fontsize=7.4, va="top", ha="right")
a2.set_title("(b) what happens when the topic shifts", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_probe")
