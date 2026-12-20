"""Chapter 2: where the time goes in one Transformer layer (forward pass).

An idealised roofline estimate, not a measurement: each kernel takes
max(FLOPs / P, bytes / B) on an accelerator with the A100's peaks (312
TFLOP/s bf16, 2 TB/s); no launch overheads; matmuls assumed to reach the
roof.  Shape: d = 4096, 32 heads of 128, sequence 2048, batch 4 sequences
(M = 8192 tokens), bf16, pre-LayerNorm block with a GELU MLP (4d), no
biases or dropout.  FLOPs per element: LayerNorm 8, softmax 5, GELU 10,
scale/mask/add 1.
  eager : every operation is its own kernel (reads inputs from and writes
          outputs to memory);
  fused : scale+mask+softmax in one kernel; GELU and the residual adds
          fused into the neighbouring matmuls;
  +attn : additionally the whole attention computation fused into one
          kernel that never writes the score matrix (Chapter 6).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BW = 312e12, 2.0e12
d, h, dh, T, nb = 4096, 32, 128, 2048, 4
M, by = nb * T, 2
S = nb * h * T * T           # entries of all attention-score matrices


def mm(m, k, n, extra=0):
    return 2 * m * k * n, by * (m * k + k * n + m * n) + extra


def ew(elems, flops, rw):
    return flops * elems, by * rw * elems


def heads(fq):
    return fq[0] * nb * h, fq[1] * nb * h


def ops(mode):
    L = [("LayerNorm 1", "norm", ew(M * d, 8, 2)), ("QKV projection", "mm", mm(M, d, 3 * d))]
    if mode == "flash":
        L.append(("attention (fused)", "attn",
                  (nb * h * (4 * T * T * dh + 7 * T * T), nb * h * by * 4 * T * dh)))
    else:
        L.append(("scores $QK^{\\mathsf{T}}$", "mm", heads(mm(T, dh, T))))
        if mode == "eager":
            L += [("scale", "ew", ew(S, 1, 2)), ("mask", "ew", ew(S, 1, 2)),
                  ("softmax", "norm", ew(S, 5, 2))]
        else:
            L.append(("scale+mask+softmax", "norm", ew(S, 7, 2)))
        L.append(("weights $\\times V$", "mm", heads(mm(T, T, dh))))
    if mode == "eager":
        L += [("output projection", "mm", mm(M, d, d)), ("residual add", "ew", ew(M * d, 1, 3))]
    else:
        L.append(("out proj + add", "mm", mm(M, d, d, by * M * d)))
    L.append(("LayerNorm 2", "norm", ew(M * d, 8, 2)))
    up = mm(M, d, 4 * d)
    if mode == "eager":
        L += [("MLP up", "mm", up), ("GELU", "ew", ew(M * 4 * d, 10, 2)),
              ("MLP down", "mm", mm(M, 4 * d, d)), ("residual add ", "ew", ew(M * d, 1, 3))]
    else:
        L += [("MLP up + GELU", "mm", (up[0] + 10 * M * 4 * d, up[1])),
              ("MLP down + add", "mm", mm(M, 4 * d, d, by * M * d))]
    return L


def times(L):
    return [(n, c, W, Q, max(W / P, Q / BW)) for n, c, (W, Q) in L]


fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.0),
                             gridspec_kw=dict(wspace=0.75, width_ratios=[1.25, 1]))
E = times(ops("eager"))
cols = {"mm": lm.BLUE, "attn": lm.PURPLE, "norm": lm.CORAL, "ew": lm.GOLD}
y = np.arange(len(E))[::-1]
for yi, (n, c, W, Q, t) in zip(y, E):
    memb = W / Q < P / BW
    col = cols[c]
    ax.barh(yi, t * 1e3, color=col, height=0.66, zorder=3,
            hatch="////" if memb else None, edgecolor="white", lw=0)
    ax.text(t * 1e3 + 0.05, yi, f"{t*1e3:.2f}", va="center", fontsize=7, color=lm.INK)
ax.set_yticks(y)
ax.set_yticklabels([e[0] for e in E], fontsize=7.4)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("estimated time (ms)")
ax.set_xlim(0, 4.3)
ax.spines["left"].set_visible(False)
ax.set_title("(a) eager: one kernel per operation", loc="left", fontsize=8.5, pad=3)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=lm.GRAY, edgecolor="white", hatch="////", lw=0,
                         label="memory-bound"),
                   Patch(facecolor=lm.GRAY, label="compute-bound")],
          loc="center right", fontsize=7, handlelength=1.4, handleheight=0.9,
          frameon=False, bbox_to_anchor=(1.0, 0.5))

modes = [("eager", "eager"), ("fused", "fused"), ("flash", "+ fused\nattention")]
tot_eager = sum(e[4] for e in E)
xs = []
for i, (m, lab) in enumerate(modes):
    R = times(ops(m))
    tot = sum(r[4] for r in R)
    bottom = 0
    for c in ["mm", "attn", "norm", "ew"]:
        tt = sum(r[4] for r in R if r[1] == c) * 1e3
        if tt > 0:
            bx.bar(i, tt, bottom=bottom, color=cols[c], width=0.62, zorder=3)
            bottom += tt
    bx.text(i, bottom + 0.25, f"{tot*1e3:.1f} ms", ha="center", fontsize=7.4)
    print(m, "total", tot * 1e3, "speedup vs eager", tot_eager / tot)
bx.set_xticks(range(3))
bx.set_xticklabels([l for _, l in modes], fontsize=7.6)
bx.tick_params(axis="x", length=0)
bx.set_ylabel("estimated time for the layer (ms)")
bx.set_ylim(0, 22)
bx.set_title("(b) fusing kernels", loc="left", fontsize=8.5, pad=3)
WE = sum(e[2] for e in E)
share_f = {c: sum(e[2] for e in E if e[1] == c) / WE for c in cols}
share_t = {c: sum(e[4] for e in E if e[1] == c) / tot_eager for c in cols}
print("eager FLOP share", share_f, "time share", share_t)
hand = [Patch(color=lm.GOLD, label="element-wise"),
        Patch(color=lm.CORAL, label="softmax, LayerNorm"),
        Patch(color=lm.PURPLE, label="fused attention"),
        Patch(color=lm.BLUE, label="matmuls")]
bx.legend(handles=hand, loc="upper right", fontsize=7, handlelength=1.0,
          handleheight=0.8, borderaxespad=0.0, bbox_to_anchor=(1.02, 1.02))
lm.save(fig, __file__, "ch02_layer")
