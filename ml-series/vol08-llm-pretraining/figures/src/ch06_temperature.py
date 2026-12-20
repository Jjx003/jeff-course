"""Chapter 6: temperature reshapes one real next-token distribution.

Distribution: the Newton toy model's prediction after "... the rays of"
(trigram part only, so the figure does not depend on a longer context).
Panels (a)-(c): the eight most likely words, plus the total mass of all the
other words, at temperatures 0.5, 1 and 2.  Panel (d): entropy in bits as a
function of temperature, from the greedy limit (0 bits) towards the uniform
limit log2 V.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_toylm import ToyLM, apply_temperature

lm.setup(accent="4A235A")
A = lm.ACCENT
model = ToyLM(kappa=None)
u, v = model.encode(["rays", "of"])
p = model.p_kn(u, v).copy()   # p_kn returns a cached array: never modify it
p[model.unk] = 0
p /= p.sum()
order = np.argsort(-p)[:8]
labels = [model.vocab[i] for i in order]
V = model.V - 1   # <unk> excluded


def H(q):
    q = q[q > 0]
    return -(q * np.log2(q)).sum()


taus = [0.5, 1.0, 2.0]
cols = [lm.BLUE, A, lm.CORAL]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.18)
for k, (tau, col) in enumerate(zip(taus, cols)):
    ax = fig.add_subplot(gs[0, k])
    q = apply_temperature(p, tau)
    vals = list(q[order]) + [1 - q[order].sum()]
    y = np.arange(len(vals))[::-1]
    ax.barh(y[:-1], vals[:-1], color=col, height=0.72)
    ax.barh(y[-1], vals[-1], color=col, alpha=0.35, height=0.72, hatch="////", edgecolor="white", lw=0)
    for yy, vv in zip(y, vals):
        ax.text(vv + 0.02, yy, f"{vv:.2f}", va="center", fontsize=6.6, color="#555555")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", ".5", "1"])
    if k == 0:
        ax.set_yticks(y)
        ax.set_yticklabels(labels + [f"{V - 8:,} others"], fontsize=7.2)
    else:
        ax.set_yticks(y)
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"({'abc'[k]}) $\\tau = {tau:g}$", fontsize=8.5, loc="left", color=col)
    ax.text(0.97, 0.32, f"entropy\n{H(q):.1f} bits", transform=ax.transAxes, ha="right",
            fontsize=7, color=col, va="center", linespacing=1.1)
    print(tau, np.round(vals, 3), H(q))

ax = fig.add_subplot(gs[0, 3])
tt = np.logspace(-1.5, 1.5, 300)
hh = [H(apply_temperature(p, t)) for t in tt]
ax.plot(tt, hh, color=A)
ax.axhline(np.log2(V), color=lm.GRAY, lw=0.8, ls="--")
ax.text(0.035, np.log2(V) + 0.3, f"uniform over all words: {np.log2(V):.1f}", fontsize=6.8,
        color=lm.GRAY, va="bottom")
for tau, col in zip(taus, cols):
    ax.plot(tau, H(apply_temperature(p, tau)), "o", color=col, ms=4, zorder=5)
ax.text(0.04, 0.6, "greedy\nlimit", fontsize=6.8, color="#555555")
ax.set_xscale("log")
ax.set_xlim(tt[0], tt[-1])
ax.set_ylim(0, 13)
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0.1", "1", "10"])
ax.set_xlabel("temperature $\\tau$", labelpad=1)
ax.yaxis.tick_right()
ax.yaxis.set_label_position("right")
ax.spines["right"].set_visible(True)
ax.spines["left"].set_visible(False)
ax.set_ylabel("entropy (bits)", labelpad=3)
ax.set_title("(d) entropy rises with $\\tau$", fontsize=8.5, loc="left")
fig.text(0.09, 0.99, "next word after \u201c\u2026 the rays of\u201d", fontsize=7.5, color="#555555",
         ha="left", va="bottom", style="italic")
lm.save(fig, __file__, "ch06_temperature")
