"""Ch07: ridge regularisation tames sample-wise double descent; the optimal ridge removes it."""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

P, S2, R2 = 100, 0.25, 1.0
LSTAR = S2 * P / R2          # = 25, Bayes-optimal for w ~ N(0, (R2/P) I)
rng = np.random.default_rng(11)
ns = np.array([5, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 100, 102, 105, 110, 120, 140,
               160, 200, 250, 300])
lams = [0.0, 1.0, 5.0, LSTAR, 200.0]
def compute():
    TRIALS = 150
    err = np.zeros((len(lams), len(ns), TRIALS))
    for j, n in enumerate(ns):
        for t in range(TRIALS):
            w = rng.standard_normal(P) * np.sqrt(R2 / P)
            X = rng.standard_normal((n, P))
            y = X @ w + np.sqrt(S2) * rng.standard_normal(n)
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            uy = U.T @ y
            for i, lam in enumerate(lams):
                # ridge via SVD; lam = 0 gives the min-norm solution (pinv)
                f = np.where(s > 1e-10, s / (s ** 2 + lam), 0.0) if lam > 0 else np.where(s > 1e-10, 1 / s, 0.0)
                wh = Vt.T @ (f * uy)
                err[i, j, t] = np.sum((wh - w) ** 2) + S2
    return err.mean(axis=2).tolist()

import json
CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "ch07_ridge.json"
if CACHE.exists():
    mean = np.array(json.loads(CACHE.read_text()))
else:
    mean = np.array(compute())
    CACHE.write_text(json.dumps(mean.tolist()))

fig, ax = lm.figure("text", aspect=0.62)
cols = [lm.GRAY, lm.BLUE, lm.PURPLE, lm.ACCENT, lm.GREEN]
names = [r"$\lambda=0$ (ridgeless)", r"$\lambda=1$", r"$\lambda=5$",
         r"$\lambda^\star=\sigma^2 D/r^2=25$ (optimal)", r"$\lambda=200$"]
for i in range(len(lams)):
    lw = 2.2 if lams[i] == LSTAR else 1.3
    ax.plot(ns, mean[i], color=cols[i], lw=lw, marker="o", ms=2.2, zorder=3 if lams[i] == LSTAR else 2)
ax.set_yscale("log")
ax.set_ylim(0.25, 12)
ax.set_xlim(0, 300)
ax.set_yticks([0.3, 0.5, 1, 2, 5, 10])
ax.set_yticklabels(["0.3", "0.5", "1", "2", "5", "10"])
ax.axvline(P, color=lm.GRAY, lw=0.7, ls=":")
ax.set_xlabel(r"number of training examples $N$ ($D=100$)")
ax.set_ylabel("test mean squared error")
lab = {0: (112, 7.5), 1: (125, 2.25), 2: (150, 1.18), 3: (12, 0.5), 4: (215, 0.88)}
for i, (x, y) in lab.items():
    ax.text(x, y, names[i], color=cols[i], fontsize=7.8, ha="left")
lm.save(fig, __file__, "ch07_ridge")
print(np.round(mean, 3))
print("monotone optimal?", np.all(np.diff(mean[3]) <= 0.01))
