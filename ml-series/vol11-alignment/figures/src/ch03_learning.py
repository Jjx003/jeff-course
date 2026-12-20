"""Ch 3: how accurate can a reward model get? (synthetic)

Responses are feature vectors phi in R^40 drawn from N(0, I). A hidden "true"
reward r*(phi) = w*.phi, with |w*| chosen so that two independent simulated
labellers agree on 73% of pairs (the Bradley-Terry noise model). A linear
reward model is fitted by L-BFGS to N labelled pairs (BT loss + a small L2
penalty, 1e-3). Accuracy on its own training labels and on fresh, held-out
labels (20,000 pairs), averaged over 20 seeds; band = +/- 1 s.d. Dashed: the
best possible held-out accuracy E[max(p, 1-p)] (achieved by r* itself) and
the labeller-labeller agreement E[p^2 + (1-p)^2].
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.optimize import minimize, brentq
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda z: 1 / (1 + np.exp(-z))
D = 40
zs = np.random.default_rng(0).standard_normal(400_000)


def agree(s):   # labeller agreement when Delta* ~ N(0, s^2)
    p = sig(s * zs)
    return np.mean(p ** 2 + (1 - p) ** 2)


s_star = brentq(lambda s: agree(s) - 0.73, 0.1, 20)
p_all = sig(s_star * zs)
ceiling = np.mean(np.maximum(p_all, 1 - p_all))
print(f"sd of true margin {s_star:.3f}; agreement 0.73; ceiling {ceiling:.4f}")


def fit(dX, y, lam=1e-3):
    def f(w):
        m = dX @ w
        s = np.where(y == 1, m, -m)
        return np.mean(np.logaddexp(0, -s)) + lam * w @ w, \
            dX.T @ (-(y * 2 - 1) * sig(-s)) / len(y) + 2 * lam * w
    return minimize(f, np.zeros(D), jac=True, method="L-BFGS-B").x


Ns = np.unique(np.round(np.logspace(np.log10(20), np.log10(20000), 13)).astype(int))
tr, te = np.zeros((20, len(Ns))), np.zeros((20, len(Ns)))
for seed in range(20):
    rng = np.random.default_rng(seed)
    w_star = rng.standard_normal(D)
    w_star *= s_star / (np.sqrt(2) * np.linalg.norm(w_star))
    dXt = rng.standard_normal((20000, D)) - rng.standard_normal((20000, D))
    yt = (rng.random(20000) < sig(dXt @ w_star)).astype(int)
    for k, N in enumerate(Ns):
        dX = rng.standard_normal((N, D)) - rng.standard_normal((N, D))
        y = (rng.random(N) < sig(dX @ w_star)).astype(int)
        w = fit(dX, y)
        tr[seed, k] = np.mean((dX @ w > 0) == (y == 1))
        te[seed, k] = np.mean((dXt @ w > 0) == (yt == 1))
for N, a, b in zip(Ns, tr.mean(0), te.mean(0)):
    print(N, round(a, 3), round(b, 3))

fig, ax = lm.figure("text", aspect=0.55)
for M, c, lab in [(tr, lm.GRAY, "accuracy on its own training pairs"),
                  (te, lm.ACCENT, "accuracy on new pairs")]:
    m, s = M.mean(0), M.std(0)
    ax.fill_between(Ns, m - s, m + s, color=c, alpha=0.18, lw=0)
    ax.plot(Ns, m, color=c, lw=1.8)
ax.axhline(ceiling, color=lm.ACCENT, lw=0.8, ls=(0, (4, 2)))
ax.axhline(0.73, color=lm.CORAL, lw=0.8, ls=(0, (4, 2)))
ax.axhline(0.5, color="#CCCCCC", lw=0.6)
ax.text(21, ceiling + 0.012, f"best possible: {100 * ceiling:.0f}%", color=lm.ACCENT, fontsize=7.5)
ax.text(21000, 0.73 - 0.032, "two labellers agree: 73%", ha="right", color=lm.CORAL, fontsize=7.5)
ax.text(21, 0.515, "coin flip", color=lm.GRAY, fontsize=7.5)
ax.text(330, 0.885, "on its own training pairs", color=lm.GRAY, fontsize=7.8)
ax.text(330, 0.70, "on new pairs", color=lm.ACCENT, fontsize=7.8)
lm.annotate(ax, "memorising noise", xy=(Ns[2], tr.mean(0)[2]),
            xytext=(140, 0.975), color=lm.GRAY)
ax.set_xscale("log")
ax.set_xlim(18, 22000)
ax.set_ylim(0.45, 1.04)
ax.set_xticks([20, 100, 1000, 10000])
ax.set_xticklabels(["20", "100", "1,000", "10,000"])
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_yticklabels(["50%", "60%", "70%", "80%", "90%", "100%"])
ax.set_xlabel("number of labelled comparisons $N$")
ax.set_ylabel("agreement with labels")
lm.save(fig, __file__, "ch03_learning")
