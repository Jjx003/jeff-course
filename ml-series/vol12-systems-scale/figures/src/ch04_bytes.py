"""Chapter 4, Section 2: bytes per parameter under different recipes.

Pure bookkeeping (no measurement): bytes held per parameter for the model
states only (weights, gradients, optimizer state), activations excluded.
  inference:   int4 0.5, int8 1, bf16 2
  fp32 SGD:            weights 4 + grads 4
  fp32 SGD+momentum:   + momentum 4
  fp32 Adam:           + m 4 + v 4
  mixed-precision Adam: bf16 weights 2 + bf16 grads 2 + fp32 master 4 + m 4 + v 4
  ... with 8-bit Adam states (Dettmers et al. 2021): m 1 + v 1
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
C = {"w": "#9AA3AE", "g": lm.GOLD, "M": "#B9B1DA", "m": lm.PURPLE, "v": lm.CORAL}
NAMES = {"w": "weights", "g": "gradients", "M": "fp32 master copy", "m": "first moment $m$ (momentum)",
         "v": "second moment $v$"}
rows = [  # label, [(kind, bytes)]
    ("run in int4", [("w", 0.5)]),
    ("run in int8", [("w", 1)]),
    ("run in bf16", [("w", 2)]),
    None,
    ("SGD, fp32", [("w", 4), ("g", 4)]),
    ("SGD + momentum, fp32", [("w", 4), ("g", 4), ("m", 4)]),
    ("Adam, fp32", [("w", 4), ("g", 4), ("m", 4), ("v", 4)]),
    ("Adam, mixed precision", [("w", 2), ("g", 2), ("M", 4), ("m", 4), ("v", 4)]),
    ("8-bit Adam, mixed precision", [("w", 2), ("g", 2), ("M", 4), ("m", 1), ("v", 1)]),
]
fig, ax = lm.figure("text", aspect=0.62)
y = 0
yt, yl = [], []
for r in rows:
    if r is None:
        y -= 0.55
        continue
    lab, segs = r
    x = 0
    for k, v in segs:
        ax.barh(y, v, left=x, height=0.68, color=C[k], edgecolor="white", lw=0.8)
        if v >= 1:
            ax.text(x + v / 2, y, f"{v:g}", ha="center", va="center", fontsize=7.4,
                    color="white" if k in ("m", "v") else "#333333")
        x += v
    ax.text(x + 0.25, y, f"{x:g} B", va="center", fontsize=8, color=lm.INK, fontweight="bold")
    yt.append(y); yl.append(lab)
    y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 18.5)
ax.set_xticks([0, 4, 8, 12, 16])
ax.set_xlabel("bytes per parameter (model states only)")
ax.text(18.4, yt[0] + 0.05, "running a model", ha="right", va="center", fontsize=8,
        color="#666666", style="italic")
ax.text(18.4, yt[3] + 0.75, "training a model", ha="right", va="center", fontsize=8,
        color="#666666", style="italic")
# legend as small swatches
from matplotlib.patches import Patch
handles = [Patch(color=C[k], label=NAMES[k]) for k in ("w", "m", "g", "v", "M")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, -0.42), ncol=3,
          fontsize=7.4, handlelength=1.1, columnspacing=1.0)
lm.save(fig, __file__, "ch04_bytes")
