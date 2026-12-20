"""Chapter 4: learning-rate schedules on the noisy quadratic model (NQM).

The NQM (used e.g. by Zhang et al. 2019 to study batch sizes): loss
L = 1/2 sum_i h_i theta_i^2 with curvatures h_i = i^-1.5 (i = 1..1000), and
minibatch gradients g_i = h_i theta_i + noise of variance c_i / B with
c_i = h_i, starting from theta_i^2 = 10. Plain SGD then has an EXACT recursion for the expected squared
coordinates, s_i <- (1 - eta h_i)^2 s_i + eta^2 c_i / B, so every curve here
is the exact expected loss: no sampling noise, no hand drawing.
  ch04_nqm    (a) constant learning rates and their noise floors, plus a
              cosine decay; (b) cosine vs warmup-stable-decay (WSD) and the
              bias of reading a long run part-way through.
  ch04_batch  (a) steps to reach a target loss vs batch size (learning rate
              tuned per batch size); (b) the same runs as steps vs examples,
              with the fitted hyperbola (S/Smin - 1)(E/Emin - 1) = 1.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
n = 1000
h = np.arange(1, n + 1) ** -1.5
c = h.copy()
s0 = np.full(n, 10.0)


def run(etas, B=1.0):
    s = s0.copy(); out = np.empty(len(etas))
    for t, e in enumerate(etas):
        s = (1 - e * h) ** 2 * s + e * e * c / B
        out[t] = 0.5 * (h * s).sum()
    return out


def floor(eta, B=1.0):
    return (eta * c / (2 * B * (2 - eta * h))).sum()


def cosine(T, peak):
    t = np.arange(1, T + 1)
    return peak * 0.5 * (1 + np.cos(np.pi * t / T))


def wsd(T, peak, frac=0.2):
    e = np.full(T, peak); k = int(frac * T)
    e[T - k:] = peak * np.linspace(1, 0, k + 1)[1:]
    return e


T = 3000
t = np.arange(1, T + 1)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                              gridspec_kw=dict(wspace=0.42))
# ---- (a) constant learning rates and floors (long run, log axis)
Ta = 30000
ta = np.arange(1, Ta + 1)
cols = {1.0: lm.CORAL, 0.5: lm.GOLD, 0.25: lm.GREEN}
for eta, col in cols.items():
    L = run(np.full(Ta, eta))
    ax.plot(ta, L, color=col, lw=1.4)
    ax.axhline(floor(eta), color=col, lw=0.7, ls=(0, (2, 2)))
    ax.text(Ta * 1.45, floor(eta), rf"$\eta={eta:g}$", color=col, fontsize=7.5, va="center")
Lc = run(cosine(Ta, 1.0))
ax.plot(ta, Lc, color=A, lw=1.8)
lm.annotate(ax, "cosine decay\nfrom 1 to 0", xy=(Ta * 0.97, Lc[int(Ta * 0.97)]), xytext=(150, 0.06),
            color=A)
lm.annotate(ax, "noise floors\n(dashed)", xy=(2000, floor(1.0)), xytext=(80, 0.25), color=lm.INK)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, Ta); ax.set_ylim(0.03, 12)
ax.set_xlabel("step", labelpad=1); ax.set_ylabel("expected loss", labelpad=1)
ax.set_title("(a) constant rates stall on a floor", fontsize=8.5, loc="left")

# ---- (b) cosine vs WSD, and reading a long run early
Lcos = run(cosine(T, 1.0))
Lshort = run(cosine(1000, 1.0))
Lw = run(wsd(T, 1.0))
ax2.plot(t, Lcos, color=A, lw=1.6)
ax2.plot(t, Lw, color=lm.BLUE, lw=1.6)
ax2.plot(np.arange(1, 1001), Lshort, color=A, lw=1.1, ls=(0, (3, 1.5)))
# WSD lets you branch a cooldown off the stable phase at any point
for b in [2000]:
    e = np.concatenate([np.full(b - int(0.2 * b), 1.0), np.linspace(1, 0, int(0.2 * b) + 1)[1:]])
    Lb = run(e)
    ax2.plot(np.arange(b - int(0.2 * b) + 1, b + 1), Lb[b - int(0.2 * b):], color=lm.BLUE, lw=1.0,
             ls=(0, (3, 1.5)))
    ax2.plot([b], [Lb[-1]], "o", color=lm.BLUE, ms=3)
ax2.annotate("", xy=(1000, Lshort[-1]), xytext=(1000, Lcos[999]),
             arrowprops=dict(arrowstyle="<->", color=lm.CORAL, lw=0.9, shrinkA=0, shrinkB=0))
lm.annotate(ax2, "same step,\ndifferent loss", xy=(1000, 0.5 * (Lshort[-1] + Lcos[999])),
            xytext=(1080, 0.16), color=lm.CORAL)
lm.annotate(ax2, "3000-step cosine", xy=(2300, Lcos[2299]), xytext=(1900, 0.07), color=A)
lm.annotate(ax2, "1000-step\ncosine", xy=(850, Lshort[849]), xytext=(80, 0.3), color=A)
ax2.text(1250, Lw[1249] + 0.09, "WSD", color=lm.BLUE, fontsize=7.5)
lm.annotate(ax2, "WSD cooldown branched\noff at step 2000", xy=(1760, 0.5 * (1.2 + 0.39) + 0.12),
            xytext=(1350, 1.85), color=lm.BLUE)
ax2.set_xlim(0, T); ax2.set_ylim(0, 2.4)
ax2.set_ylabel("expected loss (linear axis)", labelpad=1)
ax2.set_xlabel("step", labelpad=1)
ax2.set_title("(b) schedules that end, and when", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_nqm")
print("floors", {e: floor(e) for e in cols}, "cos end", Lcos[-1], "wsd end", Lw[-1],
      "cos@1000", Lcos[999], "short end", Lshort[-1])

# ---------------------------------------------------------------- batch size
target = 1.0
etas = np.linspace(0.02, 1.98, 99)


def steps_to(target, eta, B, cap=20000):
    s = s0.copy()
    for k in range(1, cap + 1):
        s = (1 - eta * h) ** 2 * s + eta * eta * c / B
        if 0.5 * (h * s).sum() <= target:
            return k
    return np.inf


Bs = 2.0 ** np.arange(-2, 9)
best = []
for B in Bs:
    # floor must be below target: eta < ~4 B target / sum(c); scan a log grid
    grid = np.geomspace(0.005, 1.98, 40)
    S = [steps_to(target, e, B) for e in grid]
    k = int(np.argmin(S)); best.append((B, S[k], grid[k]))
best = np.array(best)
S, B = best[:, 1], best[:, 0]
E = S * B
# fit Smin, Emin in (S/Smin - 1)(E/Emin - 1) = 1  <=>  S = Smin (1 + Bn/B)
from scipy.optimize import least_squares
res = least_squares(lambda p: np.log(np.exp(p[0]) * (1 + np.exp(p[1]) / B)) - np.log(S),
                    x0=[np.log(S.min()), 0.0])
Smin, Bn = np.exp(res.x)
Emin = Smin * Bn
print("Smin", Smin, "Bnoise", Bn, "Emin", Emin)
for row in best:
    print(row)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                              gridspec_kw=dict(wspace=0.3))
Bf = np.geomspace(B.min() * 0.8, B.max() * 1.2, 200)
ax.plot(Bf, Smin * (1 + Bn / Bf), color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
ax.plot(B, S, "o", color=A, ms=4, zorder=5)
ax.axvline(Bn, color=lm.CORAL, lw=0.8, ls=":")
ax.text(Bn * 1.15, S.max() * 0.75, r"$B_{\mathrm{noise}}$", color=lm.CORAL, fontsize=8.5)
ax.axhline(Smin, color=lm.GRAY, lw=0.6, ls=":")
ax.text(B.max() * 1.15, Smin, r"$S_{\min}$", color=lm.GRAY, fontsize=8, ha="left", va="center")
ax.text(B.min() * 0.95, 150, "double the batch,\nhalve the steps", color=A, fontsize=7.5)
ax.text(B.max() * 1.1, Smin * 2.3, "bigger batches\nbarely help", color=A, fontsize=7.5, ha="right")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("batch size $B$", labelpad=1); ax.set_ylabel("steps to reach target", labelpad=1)
ax.set_title("(a) steps vs batch size", fontsize=8.5, loc="left")

Sf = np.geomspace(Smin * 1.02, S.max() * 1.3, 300)
ax2.plot(Sf, Emin * (1 + 1 / (Sf / Smin - 1)), color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
ax2.plot(S, E, "o", color=A, ms=4, zorder=5)
for Bi, Si, Ei in zip(B, S, E):
    if Bi in (0.25, 1, 4, 16, 64, 256):
        ax2.text(Si * 1.15, Ei * 1.06, f"$B={Bi:g}$", fontsize=7, color=lm.INK,
                 ha="left", va="bottom")
ax2.axvline(Smin, color=lm.GRAY, lw=0.6, ls=":"); ax2.axhline(Emin, color=lm.GRAY, lw=0.6, ls=":")
ax2.text(Smin * 1.06, E.max() * 1.45, r"$S_{\min}$", color=lm.GRAY, fontsize=8, ha="left")
ax2.text(S.max() * 1.25, Emin * 0.8, r"$E_{\min}$", color=lm.GRAY, fontsize=8, ha="right", va="top")
ax2.plot([2 * Smin], [2 * Emin], "*", color=lm.CORAL, ms=8, zorder=6)
lm.annotate(ax2, "$B=B_{\\mathrm{noise}}$: twice the\nminimum of each", xy=(2 * Smin, 2 * Emin),
            xytext=(2.6 * Smin, 6 * Emin), color=lm.CORAL)
ax2.set_xscale("log"); ax2.set_yscale("log")
from matplotlib.ticker import NullFormatter
ax2.yaxis.set_minor_formatter(NullFormatter()); ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel("optimisation steps $S$", labelpad=1)
ax2.set_ylabel("examples processed $E = SB$", labelpad=1)
ax2.set_title("(b) the steps--examples trade-off", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_batch")
