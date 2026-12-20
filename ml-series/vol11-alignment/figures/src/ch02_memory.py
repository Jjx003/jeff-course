"""Ch 2: memory needed to fine-tune, by method (arithmetic, not measurement).

Counts bytes for model state only (activations, which depend on batch and
sequence length, are excluded). Full fine-tuning with mixed-precision AdamW:
bf16 weights (2 B) + bf16 gradients (2 B) + fp32 master weights (4 B) + two
fp32 Adam moments (8 B) = 16 bytes per parameter. LoRA: frozen bf16 weights
(2 B/param) + adapters (rank 16 on every linear layer of every block) at
16 B per adapter parameter. QLoRA: frozen weights in NF4 with double
quantisation (4 + 8/64 + 32/(64*256) bits = 4.127 bits/param) + the same
adapters. Shapes: Llama-2-7B (d=4096, ffn 11008, 32 layers, 6.74e9 params)
and LLaMA-65B (d=8192, ffn 22016, 80 layers, 65.2e9 params).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")


def lora_params(d, f, L, r=16):
    return L * (4 * r * (d + d) + 3 * r * (d + f))


models = [("(a) a 7B model (Llama 2 7B shape)", 6.74e9, lora_params(4096, 11008, 32)),
          ("(b) a 65B model (LLaMA 65B shape)", 65.2e9, lora_params(8192, 22016, 80))]
nf4_bytes = (4 + 8 / 64 + 32 / (64 * 256)) / 8

fig, axes = lm.figure("wide", aspect=0.40, nrows=2, gridspec_kw=dict(hspace=0.95))
for ax, (title, N, P) in zip(axes, models):
    GB = 1e9
    rows = {
        "full fine-tuning": [(2 * N / GB, lm.ACCENT, "weights (bf16)"),
                             (2 * N / GB, lm.CORAL, "gradients"),
                             (12 * N / GB, lm.GOLD, "Adam moments + fp32 copy")],
        "LoRA": [(2 * N / GB, lm.ACCENT, "frozen weights (bf16)"),
                 (16 * P / GB, lm.GREEN, "adapters")],
        "QLoRA": [(nf4_bytes * N / GB, "#8CC3E8", "frozen weights (4-bit)"),
                  (16 * P / GB, lm.GREEN, "adapters")],
    }
    names = list(rows)[::-1]
    for y, name in enumerate(names):
        left = 0
        for v, c, lab in rows[name]:
            ax.barh(y, v, left=left, color=c, height=0.62, edgecolor="white", lw=0.5)
            left += v
        ax.text(left + 0.01 * ax.get_xlim()[1], y, "", va="center")
        total = left
        ax.text(total + 0.012 * 16 * N / GB * 1.18, y, f"{total:,.0f} GB" if total >= 10 else f"{total:.1f} GB",
                va="center", fontsize=7.5, color=lm.INK,
                bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_yticks(range(3))
    ax.set_yticklabels(names, fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5)
    full = 16 * N / 1e9
    ax.set_xlim(0, full * 1.18)
    print(title, {n: round(sum(v for v, _, _ in rows[n]), 2) for n in rows}, "adapter params", P)
    for g in ((24, 48, 80) if N < 1e10 else (48,)):
        ax.axvline(g, color=lm.GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_xlabel("memory for model state (GB)", fontsize=8)
for ax in axes:
    ax.set_ylim(-0.45, 2.95)
axes[0].text(24, 2.62, "24", fontsize=6.5, color=lm.GRAY, ha="center", bbox=dict(fc="white", ec="none", pad=0.8))
axes[0].text(48, 2.62, "48", fontsize=6.5, color=lm.GRAY, ha="center", bbox=dict(fc="white", ec="none", pad=0.8))
axes[0].text(78.5, 2.62, "80 GB: memory of common GPUs", fontsize=6.5, color=lm.GRAY, ha="left", bbox=dict(fc="white", ec="none", pad=0.8))
axes[1].text(48, 2.62, "48 GB: one large GPU", fontsize=6.5, color=lm.GRAY, ha="left",
             bbox=dict(fc="white", ec="none", pad=0.8))
# key on top panel
from matplotlib.patches import Patch
handles = [Patch(color=lm.ACCENT, label="weights (bf16)"), Patch(color="#8CC3E8", label="weights (4-bit NF4)"),
           Patch(color=lm.CORAL, label="gradients"), Patch(color=lm.GOLD, label="optimiser states + fp32 copy"),
           Patch(color=lm.GREEN, label="LoRA adapters (all states)")]
axes[0].legend(handles=handles, ncol=5, fontsize=6.8, loc="lower left", bbox_to_anchor=(-0.22, 1.18),
               handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
lm.save(fig, __file__, "ch02_memory")
