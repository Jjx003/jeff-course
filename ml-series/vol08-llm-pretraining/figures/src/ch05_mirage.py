"""Chapter 5: emergence as a property of the metric (Schaeffer et al. 2023 argument).
Synthetic family of models: per-token loss on the answer tokens falls as a
pure power law in training compute, l(C) = 3 (C / 1e19)^(-1/2) nats.
Per-token probability of the right token p = exp(-l).  An answer of L = 10
tokens is exactly right with probability p^L (independent errors).
Panel (d) simulates measuring exact match on finite test sets (binomial, seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(3)
GAM = 0.5
ell = lambda c: 3.0 * (c / 1e19) ** (-GAM)
C = np.logspace(19, 24, 400)
p = np.exp(-ell(C))
Cm = np.logspace(19, 24, 11)             # the 'models' we trained
pm = np.exp(-ell(Cm))
L = 10

fig, axs = plt.subplots(2, 2, figsize=(lm.WIDTHS["text"], 3.3),
                        gridspec_kw=dict(hspace=0.7, wspace=0.45))
ax = axs[0, 0]
ax.plot(C, ell(C), color=A)
ax.plot(Cm, ell(Cm), "o", color=A, ms=3)
ax.set_yscale("log")
ax.set_ylabel("loss per answer token\n(nats)", labelpad=1)
ax.set_title("(a) per-token loss", fontsize=8.5, loc="left")
ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())

ax = axs[0, 1]
ax.plot(C, p, color=lm.GRAY, lw=1.1)
ax.plot(C, p ** L, color=A, lw=1.8)
ax.plot(Cm, pm ** L, "o", color=A, ms=3)
ax.text(1.15e19, 0.86, "1 token", color=lm.GRAY, fontsize=7)
ax.text(3.2e22, 0.3, "all 10\ntokens right", color=A, fontsize=7)
ax.set_ylim(-0.03, 1.03)
ax.set_ylabel("accuracy", labelpad=1)
ax.set_title("(b) exact match", fontsize=8.5, loc="left")

ax = axs[1, 0]
ax.plot(C, L * (1 - p), color=A)
ax.plot(Cm, L * (1 - pm), "o", color=A, ms=3)
ax.set_yscale("log"); ax.set_ylim(0.07, 14)
ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylabel("expected wrong tokens\n(out of 10)", labelpad=1)
ax.set_title("(c) partial credit", fontsize=8.5, loc="left")

ax = axs[1, 1]
true = pm ** L
FLOOR = 2e-6
for n, col, mk in [(100, lm.CORAL, "s"), (100000, A, "o")]:
    meas = rng.binomial(n, true) / n
    zero = meas == 0
    big = n > 1000
    ax.plot(Cm[~zero], meas[~zero], mk, color=col, ms=2.6 if big else 5.0,
            mfc=col if big else "none", mew=1.0, zorder=5 if big else 4)
    ax.plot(Cm[zero], np.full(zero.sum(), FLOOR), mk, color=col, ms=2.6 if big else 5.0,
            mfc=col if big else "none", mew=1.0, clip_on=False, zorder=5 if big else 4)
    print(n, np.round(meas, 5))
ax.plot(C, p ** L, color=lm.GRAY, lw=0.8, zorder=0)
ax.axhline(1e-2, color=lm.CORAL, lw=0.6, ls=(0, (3, 2)))
ax.text(1.3e19, 1.4e-2, "1 in 100", color=lm.CORAL, fontsize=7)
ax.text(2.5e20, 2.0 * FLOOR, "measured as 0\nwith 100 questions", color=lm.CORAL, fontsize=7, va="bottom")
ax.text(4e22, 5e-4, "100,000\nquestions", color=A, fontsize=7)
ax.set_yscale("log"); ax.set_ylim(FLOOR, 1.6)
ax.set_yticks([1e-5, 1e-3, 1e-1]); 
ax.set_ylabel("exact match (log scale)", labelpad=1)
ax.set_title("(d) a small test set", fontsize=8.5, loc="left")
for a in axs.flat:
    a.set_xscale("log")
    a.set_xlim(7e18, 1.4e24)
    a.set_xticks([1e19, 1e20, 1e21, 1e22, 1e23, 1e24])
    a.set_xticklabels(["$10^{19}$", "", "$10^{21}$", "", "$10^{23}$", ""])
    a.set_xlabel("training compute (FLOPs)", labelpad=1)
lm.save(fig, __file__, "ch05_mirage")
for c in Cm:
    pp = np.exp(-ell(c)); print(f"{c:.1e} l={ell(c):.4f} p={pp:.4f} p10={pp**10:.5f} wrong={10*(1-pp):.3f}")
