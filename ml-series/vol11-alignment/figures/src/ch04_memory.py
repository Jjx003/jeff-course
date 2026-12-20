"""Ch 4: the four models of RLHF with PPO, in memory.

Back-of-envelope accounting for a 7-billion-parameter model (all four
models the same size), counting only weights and optimiser state:
  trainable model, mixed-precision Adam: 16 bytes/parameter
    (bf16 weights 2 + bf16 gradients 2 + fp32 master weights 4 + Adam m, v 8)
  frozen model in bf16: 2 bytes/parameter.
Activations, the KV cache used during generation, and framework overhead
come on top. (The 16-bytes rule is derived in Vol. 12, Ch. 4.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
N = 7e9
TR, FR = 16 * N / 1e9, 2 * N / 1e9          # GB
rows = [("SFT", [("policy", TR, lm.ACCENT)]),
        ("PPO, value head\non the policy", [("policy + value head", TR, lm.ACCENT),
                                           ("reference", FR, lm.GRAY), ("reward", FR, lm.PURPLE)]),
        ("PPO, separate\nvalue model", [("policy", TR, lm.ACCENT), ("value model", TR, lm.GOLD),
                                       ("reference", FR, lm.GRAY), ("reward", FR, lm.PURPLE)])]
fig, ax = lm.figure("text", aspect=0.36)
for i, (name, parts) in enumerate(rows[::-1]):
    left = 0
    for lab, v, c in parts:
        ax.barh(i, v, left=left, color=c, alpha=0.8, height=0.58, edgecolor="white", lw=0.8)
        if v > 50:
            ax.text(left + v / 2, i, f"{lab}\n{v:.0f} GB", ha="center", va="center",
                    fontsize=7, color="white")
        left += v
    ax.text(left + 4, i, f"{left:.0f} GB", va="center", fontsize=7.5, color=lm.INK)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.5)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(0, 290); ax.set_xticks([0, 50, 100, 150, 200, 250])
ax.set_xlabel("GB for weights and optimiser state (7B-parameter models)")
lm.annotate(ax, "reference and reward:\nfrozen, 14 GB each", xy=(119, 1.05), xytext=(160, 1.5),
            color=lm.PURPLE)
lm.save(fig, __file__, "ch04_memory")
print("totals", TR, TR + 2 * FR, 2 * TR + 2 * FR)
