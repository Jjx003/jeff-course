"""Chapter 3: why big models need big data (a toy regression stand-in).
Target f(x) = sin(2.5x) + 0.5 sin(9x) exp(-x^2) on [-1, 1], Gaussian noise sd 0.3.
'Small' model: degree-3 polynomial; 'large' model: degree-20 polynomial (Legendre
basis, least squares with a tiny ridge 1e-6). Test error = mean squared distance
to the true f on a dense grid; median over 40 random training sets per N."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from numpy.polynomial import legendre as L
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")
rng = np.random.default_rng(3)
f = lambda x: np.sin(2.5 * x) + 0.5 * np.sin(9 * x) * np.exp(-x ** 2)
SIG = 0.3
DEG_S, DEG_L = 3, 20


def fit(x, y, deg, lam=1e-6):
    V = L.legvander(x, deg)
    return np.linalg.solve(V.T @ V + lam * np.eye(deg + 1), V.T @ y)


xt = np.linspace(-1, 1, 1500)
Ns = np.unique(np.round(np.logspace(np.log10(10), 4, 26)).astype(int))
curves = {}
for deg in (DEG_S, DEG_L):
    med = []
    for N in Ns:
        e = []
        for s in range(40):
            x = rng.uniform(-1, 1, N); y = f(x) + SIG * rng.normal(size=N)
            e.append(np.mean((L.legval(xt, fit(x, y, deg)) - f(xt)) ** 2))
        med.append(np.median(e))
    curves[deg] = np.array(med)
cross = Ns[np.argmax(curves[DEG_L] < curves[DEG_S])]
print("crossover N ~", cross)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.32)
for k, N in enumerate([30, 3000]):
    ax = fig.add_subplot(gs[0, k])
    r = np.random.default_rng(11 + k)
    x = r.uniform(-1, 1, N); y = f(x) + SIG * r.normal(size=N)
    ax.scatter(x, y, s=4 if N < 100 else 0.6, color="#9AA0A8", alpha=0.9 if N < 100 else 0.35,
               lw=0, zorder=1)
    ax.plot(xt, f(xt), color=lm.INK, lw=0.9, ls=(0, (2, 1.5)), zorder=2)
    ax.plot(xt, L.legval(xt, fit(x, y, DEG_S)), color=lm.BLUE, lw=1.5, zorder=3)
    ax.plot(xt, np.clip(L.legval(xt, fit(x, y, DEG_L)), -3, 3), color=lm.ACCENT, lw=1.5, zorder=4)
    ax.set_ylim(-2.3, 2.3); ax.set_xlim(-1, 1)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-2, 0, 2])
    ax.set_title(f"({'ab'[k]}) $N = {N}$ examples", loc="left", fontsize=8)
    if k == 1:
        ax.text(-0.95, 1.85, "dashed: true $f$", fontsize=7.5, color=lm.INK,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9), zorder=6)
        ax.text(0.15, -1.6, "small", fontsize=7.5, color=lm.BLUE)
        ax.text(0.15, -2.05, "large", fontsize=7.5, color=lm.ACCENT)
ax = fig.add_subplot(gs[0, 2])
ax.loglog(Ns, curves[DEG_S], color=lm.BLUE, marker="o", ms=2.5)
ax.loglog(Ns, np.minimum(curves[DEG_L], 50), color=lm.ACCENT, marker="o", ms=2.5)
ax.set_ylim(1e-4, 20); ax.set_xlim(9, 1.2e4)
ax.set_xlabel("number of training examples $N$")
ax.set_ylabel("test error", labelpad=1)
ax.tick_params(axis="y", labelsize=7, pad=1.5)
ax.text(1.3e3, 0.13, "small model\n(4 parameters)", color=lm.BLUE, fontsize=7.5, ha="center")
ax.text(2.6e2, 6e-4, "large model\n(21 parameters)", color=lm.ACCENT, fontsize=7.5, ha="center")
ax.axvline(cross, color="#9AA0A8", lw=0.7, ls=":")
ax.text(cross * 1.12, 4, "the large model\npulls ahead", fontsize=7, color="#666666", va="center")
ax.set_title("(c) test error as data grows", loc="left", fontsize=8)
lm.save(fig, __file__, "ch03_capacity")
