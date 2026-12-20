"""Chapter 6 margin figure: sampling a token by cutting the unit interval.

Probabilities: the Newton toy model after "... the rays of" (trigram part,
<unk> removed), top four words and the rest lumped together.  A uniform
number u = 0.62 lands in the segment of "the".
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_toylm import ToyLM

lm.setup(accent="4A235A")
A = lm.ACCENT
model = ToyLM(kappa=None)
p = model.p_kn(*model.encode(["rays", "of"])).copy()
p[model.unk] = 0
p /= p.sum()
o = np.argsort(-p)[:3]
vals = list(p[o]) + [1 - p[o].sum()]
labs = [model.vocab[i] for i in o] + ["others"]
print(list(zip(labs, np.round(vals, 3))), np.cumsum(vals))

fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.2))
cols = [A, lm.BLUE, lm.GREEN, lm.GRAY]
left = 0
for k, (v, l, c) in enumerate(zip(vals, labs, cols)):
    ax.barh(0, v, left=left, color=c, height=0.5, edgecolor="white", lw=0.8)
    ax.text(left + v / 2, -0.33 - 0.33 * (k == 2), l, ha="center", va="top", fontsize=7, color=c)
    left += v
u = 0.62
ax.annotate(f"$u$ = {u}", (u, 0.27), (u, 0.75), ha="center", fontsize=7,
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.9), color=lm.CORAL)
ax.set_xlim(0, 1)
ax.set_ylim(-1.0, 1.0)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(["0", "0.5", "1"], fontsize=7)
ax.tick_params(axis="x", pad=8)
lm.save(fig, __file__, "ch06_invcdf")
