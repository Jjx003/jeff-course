"""Chapter 3: scaling laws in an exactly solvable toy (see ch03_toylib.py).
Figures:
  ch03_spectrum  -- where power laws come from: a power-law spectrum of
                    things to learn; an N-parameter model learns the first N.
  ch03_toy_frontier -- learning curves of 14 model sizes against compute
                    C = 6ND; their lower envelope is the compute frontier.
  ch03_toy_extrap -- fit the frontier on cheap runs, extrapolate 10,000x.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import curve_fit
import lmstyle as lm
import ch03_toylib as toy

lm.setup(accent="4A235A")
A = lm.ACCENT

# ------------------------------------------------------------------ spectrum
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.05),
                              gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1]))
k = np.arange(1, 31)
lam = toy.LAM[:30]
N = 6
ax.bar(k[:N], lam[:N], width=0.78, color=A, zorder=3)
ax.bar(k[N:], lam[N:], width=0.78, color=lm.CORAL, alpha=0.55, zorder=3)
ax.text(7.2, 0.9, f"learned by a model\nwith $N={N}$ parameters", ha="left",
        va="top", fontsize=7.5, color=A)
lm.annotate(ax, "not learned:\nthis area is the\nremaining loss", xy=(12, 0.03),
            xytext=(15, 0.42), color=lm.CORAL)
ax.set_xlabel("feature $k$ (sorted by importance)", labelpad=1)
ax.set_ylabel("share of signal $\\lambda_k$", labelpad=1)
ax.set_xlim(0.2, 30.8); ax.set_ylim(0, 1.05)
ax.set_title("(a) a long tail of things to learn", fontsize=8.5, loc="left")

Ns = 2 ** np.arange(0, 15)
ax2.loglog(Ns, toy.TAIL[Ns], "o", ms=3.2, color=lm.CORAL, zorder=4)
xx = np.logspace(0, np.log10(Ns[-1]), 50)
ax2.loglog(xx, xx ** -toy.A_EXP / toy.A_EXP, color=A, lw=1.2, zorder=3)
ax2.text(30, 1.2, "$N^{-a}/a$", color=A, fontsize=8.5)
ax2.text(1.5, 0.017, "dots: exact tail sums\n(slope $-a=-0.5$)", color=lm.CORAL, fontsize=7)
ax2.set_xlabel("parameters $N$", labelpad=1)
ax2.set_ylabel("remaining loss", labelpad=1)
ax2.set_title("(b) the tail shrinks as a power law", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch03_spectrum")

# ------------------------------------------------------------------ frontier
Ns = 2 ** np.arange(3, 17)
curves = {int(n): toy.learning_curve(int(n), 1e10) for n in Ns}
Cs = np.logspace(3.3, 13.2, 120)
best, nbest = toy.frontier(curves, Cs)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                              gridspec_kw=dict(wspace=0.3, width_ratios=[1.6, 1]))
cm = LinearSegmentedColormap.from_list("sz", ["#D9CBE3", A])
for i, n in enumerate(Ns):
    D, L = curves[int(n)]
    C = 6 * n * D
    m = C <= 2e13
    ax.loglog(C[m], L[m], color=cm(i / (len(Ns) - 1)), lw=1.0)
    if i % 3 == 0:
        ax.text(C[m][-1] * 1.25, L[m][-1], f"$N={n}$", fontsize=7, va="center",
                color=cm(i / (len(Ns) - 1)))
ax.loglog(Cs, best, color=lm.CORAL, lw=2.4, ls=(0, (4, 2)), zorder=5)
ax.fill_between(Cs, 0.01, best, color=lm.GRAY, alpha=0.10, lw=0)
ax.text(3e3, 0.14, "unreachable with\nthis much compute", fontsize=7, color=lm.GRAY)
lm.annotate(ax, "compute frontier:\nbest loss for each budget", xy=(1e9, best[np.searchsorted(Cs, 1e9)]),
            xytext=(4e5, 0.06), color=lm.CORAL)
ax.text(3e10, 1.55, "each curve: one model size,\ntrained on more and more data",
        fontsize=7.5, color=A)
ax.set_xlim(1.5e3, 3e15)
ax.set_ylim(0.045, 3.2)
ax.set_xlabel("training compute $C = 6ND$ (toy units)", labelpad=1)
ax.set_ylabel("test loss", labelpad=1)
ax.set_title("(a) learning curves and their envelope", fontsize=8.5, loc="left")

mshow = (Cs > 3e4) & (Cs < 3e12)
ax2.loglog(Cs[mshow], nbest[mshow], color=lm.CORAL, lw=1.8, drawstyle="steps-mid")
mfit = (Cs > 1e5) & (Cs < 1e12)
slope, icpt = np.polyfit(np.log(Cs[mfit]), np.log(nbest[mfit]), 1)
ax2.loglog(Cs[mshow], np.exp(icpt) * Cs[mshow] ** slope, color=A, lw=1.0, ls=(0, (2, 2)))
ax2.text(4e4, 4e3, f"fitted line:\n$N_{{\\mathrm{{opt}}}}\\propto C^{{{slope:.2f}}}$", color=A, fontsize=8)
ax2.set_xlabel("compute $C$", labelpad=1)
ax2.set_ylabel("best model size $N_{\\mathrm{opt}}$", labelpad=1)
ax2.set_title("(b) the best size grows with $C$", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch03_toy_frontier")
print("Nopt slope", slope)

# ------------------------------------------------------------------ extrapolation
fit_m = (Cs >= 1e4) & (Cs <= 1e7)
lc, lb = np.log(Cs[fit_m]), np.log(best[fit_m])
p_pure = np.polyfit(lc, lb, 1)
def model(c, E, logk, b):
    return E + np.exp(logk) * c ** (-b)
popt, _ = curve_fit(lambda lc_, E, logk, b: np.log(model(np.exp(lc_), E, logk, b)),
                    lc, lb, p0=[0.04, 1.0, 0.25], maxfev=20000)
print("pure power law slope", p_pure[0], "with E:", popt)

fig, ax = lm.figure("text", aspect=0.6)
ax.loglog(Cs, best, color=lm.GRAY, lw=1.0, zorder=2)
ax.loglog(Cs[fit_m][::3], best[fit_m][::3], "o", ms=3.5, color=A, zorder=5)
xs = np.logspace(4, 13.2, 100)
ax.loglog(xs, np.exp(np.polyval(p_pure, np.log(xs))), color=lm.GOLD, lw=1.6,
          ls=(0, (4, 2)))
ax.loglog(xs, model(xs, *popt), color=lm.GREEN, lw=1.6, ls=(0, (4, 2)))
ax.axvspan(1e4, 1e7, color=A, alpha=0.06, lw=0)
ax.text(1.15e4, 0.03, "fitted on\nthese runs only", color=A, fontsize=7.5)
ax.axhline(toy.SIG2, color=lm.GRAY, lw=0.7, ls=":")
ax.text(2e7, toy.SIG2 * 1.08, "irreducible loss $E$", color=lm.GRAY, fontsize=7.5)
i = np.searchsorted(xs, 1e11)
ax.text(1.5e9, 0.0285, "pure power law (too optimistic)",
        color=lm.WARN, fontsize=7.5, ha="center")
ax.text(1e8, 0.36, "power law + constant", color=lm.GREEN, fontsize=7.5)
lm.annotate(ax, "", xy=(3e9, model(3e9, *popt) * 1.05), xytext=(1.0e9, 0.33), color=lm.GREEN)
lm.annotate(ax, "truth: what the big\nruns actually reach", xy=(3e11, best[np.searchsorted(Cs, 3e11)]*1.03),
            xytext=(4e10, 0.2), color=lm.GRAY)
ax.set_xlabel("training compute $C$ (toy units)", labelpad=1)
ax.set_ylabel("best achievable loss", labelpad=1)
ax.set_ylim(0.025, 2.5)
ax.set_xlim(8e3, 2e13)
lm.save(fig, __file__, "ch03_toy_extrap")
j = np.searchsorted(Cs, 1e11)
print("at 1e11: truth", best[j], "pure", np.exp(np.polyval(p_pure, np.log(1e11))), "withE", model(1e11, *popt))
