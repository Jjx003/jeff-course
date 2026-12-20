"""Ch 8: an arena leaderboard is a Bradley-Terry fit with error bars.

Synthetic simulation. (a) Twelve models with true Elo-scale ratings;
14,000 pairwise "battles" with random pairs, where models 1-8 appear often
and the four newest (9-12) rarely, as on a real leaderboard shortly after a
release. Outcomes follow Bradley-Terry: P(i beats j) = 1/(1 + 10^-(R_i - R_j)/400).
Ratings are fitted by maximum likelihood (Newton's method, mean fixed at
1000); 95% intervals from 400 bootstrap resamples of the battles.
(b) Selection inflation: a developer privately tests M variants that are all
equally good and publishes only the best-scoring one. The expected excess
of the published rating over the truth is s * E[max of M standard normals],
for s = 17 and s = 6, roughly the standard errors of the
new and established models in (a). Dots: seeded simulation (20,000 trials).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(21)
K = 12
true = np.array([1180, 1165, 1150, 1120, 1105, 1080, 1050, 1020, 1175, 1140, 1100, 1060.0])
true -= true.mean() - 1000
w = np.r_[np.ones(8), 0.12 * np.ones(4)]
w /= w.sum()
nb = 14000
i = rng.choice(K, nb, p=w); j = rng.choice(K, nb, p=w)
keep = i != j; i, j = i[keep], j[keep]
c = np.log(10) / 400
pwin = 1 / (1 + np.exp(-c * (true[i] - true[j])))
y = (rng.random(len(i)) < pwin).astype(float)


def fit(i, j, y):
    r = np.zeros(K)
    for _ in range(25):
        p = 1 / (1 + np.exp(-(r[i] - r[j])))
        g = np.bincount(i, y - p, K) - np.bincount(j, y - p, K)
        q = p * (1 - p)
        H = np.zeros((K, K))
        np.add.at(H, (i, i), q); np.add.at(H, (j, j), q)
        np.add.at(H, (i, j), -q); np.add.at(H, (j, i), -q)
        r[1:] += np.linalg.solve(H[1:, 1:], g[1:])   # model 1 anchored at 0
    r = r / c
    return r - r.mean() + 1000


est = fit(i, j, y)
boot = np.array([fit(i[s], j[s], y[s]) for s in
                 (rng.integers(0, len(i), len(i)) for _ in range(400))])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
nbat = np.bincount(i, minlength=K) + np.bincount(j, minlength=K)
print("battles per model", nbat)
print("half widths", np.round((hi - lo) / 2, 1))

fig, (a1, a2) = lm.figure("wide", aspect=0.44, ncols=2,
                          gridspec_kw=dict(wspace=0.32, width_ratios=[1.15, 1]))
order = np.argsort(est)
for r_, k in enumerate(order):
    new = k >= 8
    col = lm.CORAL if new else lm.ACCENT
    a1.plot([lo[k], hi[k]], [r_, r_], color=col, lw=2.2, alpha=0.45, solid_capstyle="butt")
    a1.plot(est[k], r_, "o", ms=5, color=col, mec="white", mew=0.7, zorder=3)
    a1.plot([true[k]] * 2, [r_ - 0.3, r_ + 0.3], color=lm.INK, lw=0.9, zorder=4)
a1.set_yticks(range(K))
a1.set_yticklabels(["model %d (%d)" % (k + 1, nbat[k]) for k in order], fontsize=7.2)
a1.text(0.02, 0.97, "established models", transform=a1.transAxes, color=lm.ACCENT, fontsize=7.5, va="top")
a1.text(0.02, 0.90, "new: few battles", transform=a1.transAxes, color=lm.CORAL, fontsize=7.5, va="top")
a1.text(0.02, 0.83, "tick = true rating", transform=a1.transAxes, color=lm.INK, fontsize=7.5, va="top")
a1.set_xlabel("fitted rating with 95% bootstrap interval")
a1.set_title("(a) a leaderboard (battles in brackets)", loc="left", fontsize=8.5)

M = np.arange(1, 31)
emax = np.array([quad(lambda z, m=m: z * m * norm.pdf(z) * norm.cdf(z) ** (m - 1), -10, 10)[0]
                 for m in M])
for s, col, yl in [(17, lm.CORAL, "s.e. 17 (about 400 battles)"), (6, lm.ACCENT, "s.e. 6 (about 3,000 battles)")]:
    a2.plot(M, s * emax, color=col, lw=1.8)
    a2.text(30, s * emax[-1] + 1.2, yl, color=col, fontsize=7.5, ha="right", va="bottom")
    Ms = [1, 3, 10, 30]
    sim = [s * rng.standard_normal((20000, m)).max(1).mean() for m in Ms]
    a2.plot(Ms, sim, "o", ms=4.2, color=col, mec="white", mew=0.7, zorder=4)
a2.set_xlim(0, 31); a2.set_ylim(-2, 42)
a2.set_xlabel("variants tested privately, $M$")
a2.set_ylabel("expected inflation (rating points)")
a2.set_title("(b) publish the best of $M$ equals", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_arena")
