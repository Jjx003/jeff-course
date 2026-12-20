"""Ch 5: the optimal policy is the reference, tilted by exp(r / beta).

The six-outcome toy of Chapter 1 (Example 1.x): the reference is the
'after SFT' distribution of that example (five cross-entropy steps from the
toy base model), toy reward-model scores r, and beta = 2 (one of the two values Chapter 1
reports, where gradient ascent put 0.79 on 'correct and helpful').
(a) pi_ref; (b) the weights exp(r / beta); (c) their product, which sums to
Z; (d) the product divided by Z, the optimum of E[r] - beta KL(pi || pi_ref).
The result is checked against plain gradient ascent on the objective.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

labels = ["asks more questions", "rambles off-topic", "wrong (repeats myth)",
          "correct but curt", "correct and helpful", "rude"]
base = np.array([0.30, 0.17, 0.20, 0.15, 0.10, 0.08])
r = np.array([-1.0, -0.6, -1.5, 0.6, 1.6, -2.5])
demo = np.array([0, 0, 0, 0.25, 0.75, 0])
beta = 2.0


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


z = np.log(base)
for _ in range(5):
    z -= softmax(z) - demo
ref = softmax(z)
w = np.exp(r / beta)
prod = ref * w
Z = prod.sum()
opt = prod / Z

# check against gradient ascent on the objective
zz = np.log(ref).copy()
for _ in range(20000):
    p = softmax(zz)
    g = r - beta * (np.log(p / ref) + 1)
    zz += 0.5 * p * (g - p @ g)
assert np.abs(softmax(zz) - opt).max() < 1e-6
assert abs(opt[4] - 0.79) < 0.005   # Chapter 1, beta = 2
print("ref", ref.round(3), "w", w.round(2), "prod", prod.round(3), "Z", Z.round(3),
      "opt", opt.round(3), "E[r]", (opt @ r).round(3),
      "KL", (opt * np.log(opt / ref)).sum().round(3))

cols = [lm.GRAY, lm.GRAY, lm.CORAL, lm.GREEN, lm.ACCENT, lm.CORAL]
fig, axes = lm.figure("wide", aspect=0.34, ncols=4, sharey=True,
                      gridspec_kw=dict(wspace=0.16))
y = np.arange(6)[::-1]
data = [ref, w, prod, opt]
titles = [r"(a) $\pi_{\mathrm{ref}}(y)$",
          r"(b) $\times\ e^{\,r(y)/\beta}$",
          r"(c) $=\ \pi_{\mathrm{ref}}(y)\,e^{\,r(y)/\beta}$",
          r"(d) $\div\ Z\ =\ \pi^\star(y)$"]
xmax = [0.8, 2.9, 1.65, 1.15]
fmt = ["{:.2f}", "{:.2f}", "{:.3f}", "{:.2f}"]
for k, (ax, d, t) in enumerate(zip(axes, data, titles)):
    c = cols if k != 1 else [lm.GOLD] * 6
    ax.barh(y, d, color=c, height=0.66, alpha=1.0 if k != 2 else 0.55)
    if k == 3:
        ax.barh(y, ref, height=0.66, facecolor="none", edgecolor="#555555",
                lw=0.6, ls=(0, (2, 1.5)))
    for yi, v, v0 in zip(y, d, ref):
        ax.text((max(v, v0) if k == 3 else v) + xmax[k] * 0.025, yi, fmt[k].format(v), va="center", fontsize=7)
    ax.set_xlim(0, xmax[k])
    ax.set_title(t, loc="left", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
axes[1].axvline(1, color="#999999", lw=0.6, ls=":", zorder=0)
axes[1].text(1.04, -0.95, "1", fontsize=7, color="#777777")
axes[2].text(0.62, -1.0, f"sum $Z = {Z:.2f}$", fontsize=8, color=lm.INK)
axes[3].text(0.42, -1.0, r"dashed: $\pi_{\mathrm{ref}}$", fontsize=7.2, color="#555555")
axes[0].set_yticks(y)
axes[0].set_yticklabels([f"{l}  (" + f"{ri:+.1f}".replace("-", "\u2212") + ")"
                         for l, ri in zip(labels, r)], fontsize=7.5)
axes[0].set_ylim(-1.3, 5.6)
lm.save(fig, __file__, "ch05_tilt")
