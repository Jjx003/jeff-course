"""Ch 8, entropy: (1) the covariance rule on a 3-armed example; (2) the
entropy-bonus sweep on Apple and Treasure (20 seeds per setting)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")

# ---- (1) two worlds
pi = np.array([0.6, 0.3, 0.1])
fig, axes = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.1), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, r, title in [(axes[0], np.array([1.0, 0, 0]), "(a) the likely action is the good one"),
                     (axes[1], np.array([0, 0, 1.0]), "(b) the rare action is the good one")]:
    J = pi @ r
    A = r - J
    eta = 2.0
    dz = eta * pi * A
    new = np.exp(np.log(pi) + dz); new /= new.sum()
    H0 = -(pi * np.log(pi)).sum(); H1 = -(new * np.log(new)).sum()
    x = np.arange(3)
    ax.bar(x - 0.18, pi, width=0.34, color=lm.GRAY, alpha=0.6, label=r"$\pi$ before")
    ax.bar(x + 0.18, new, width=0.34, color=lm.ACCENT, label=r"$\pi$ after")
    for i in range(3):
        col = lm.GREEN if A[i] > 0 else lm.CORAL
        ax.text(i, -0.1, f"$A={A[i]:+.1f}$", ha="center", fontsize=7.5, color=col)
    ax.set_xticks(x); ax.set_xticklabels(["$a_1$", "$a_2$", "$a_3$"])
    ax.set_title(title, fontsize=8, loc="left")
    arrow = r"$\downarrow$" if H1 < H0 else r"$\uparrow$"
    ax.text(2.45, 0.80, f"entropy {H0:.3f} $\\to$ {H1:.3f} {arrow}", ha="right", fontsize=7.5)
    ax.set_ylim(-0.17, 0.86)
    ax.spines["bottom"].set_position(("data", 0))
    ax.tick_params(axis="x", length=0, pad=14)
axes[0].set_ylabel("probability")
axes[0].set_yticks([0, 0.2, 0.4, 0.6])
axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=7)
lm.save(fig, __file__, "ch08_entropy_two")

# ---- (2) bonus sweep
d = lab.cached("entbonus", lab.exp_entbonus)
keys = list(d.keys())
vals = [float(k) for k in keys]
xs = np.arange(len(keys))
fig, (a1, a2) = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.3))
rng = np.random.default_rng(0)
for i, k in enumerate(keys):
    f = np.array(d[k]["final"])
    a1.scatter(i + rng.uniform(-0.14, 0.14, len(f)), f, s=8, color=lm.ACCENT, alpha=0.6, lw=0)
    a1.plot([i - 0.25, i + 0.25], [f.mean()] * 2, color=lm.INK, lw=1.3)
    succ = np.mean(np.array(d[k]["treasure"]) > 0.5)
    a1.text(i, 1.06, f"{succ:.0%}", ha="center", fontsize=7.5, color=lm.ACCENT)
a1.text(-0.5, 1.15, "share of seeds that find the treasure:", fontsize=7.5, color=lm.ACCENT)
a1.set_xticks(xs); a1.set_xticklabels(["0"] + [k for k in keys[1:]])
a1.set_xlabel(r"entropy bonus coefficient $\beta_H$")
a1.set_ylabel("final return (20 seeds)")
a1.set_ylim(0.15, 1.2); a1.set_yticks([0.25, 0.5, 0.75, 1.0])
# curves of return over time for three settings
cols = {"0.0": lm.CORAL, "0.03": lm.ACCENT, "0.3": lm.PURPLE}
names = {"0.0": "no bonus", "0.03": r"$\beta_H=0.03$", "0.3": r"$\beta_H=0.3$"}
for k, col in cols.items():
    R = np.array(d[k]["ret"])
    t = np.arange(R.shape[1]) * 3
    for r in R:
        sm = np.convolve(r, np.ones(4) / 4, mode="valid")      # trailing mean, no edge artefacts
        a2.plot(t[3:], sm, color=col, lw=0.6, alpha=0.5)
a2.text(5, 1.02, names["0.03"], color=cols["0.03"], fontsize=8, va="top")
a2.text(5, 0.94, names["0.3"], color=cols["0.3"], fontsize=8, va="top")
a2.text(5, 0.86, names["0.0"], color=cols["0.0"], fontsize=8, va="top")
a2.set_xlabel("update"); a2.set_ylabel("return")
a2.set_ylim(0.1, 1.08)
lm.save(fig, __file__, "ch08_entbonus")
