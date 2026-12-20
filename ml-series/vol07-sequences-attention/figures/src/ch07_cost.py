"""Chapter 7: counting a Transformer's parameters and compute.

Configurations are the published GPT-2 sizes (Radford et al. 2019):
vocabulary 50,257, context 1,024, FFN width 4d, biases and two LayerNorms
per block plus a final LayerNorm, input and output embeddings tied.
  ch07_params.pdf  where the parameters live, GPT-2 small to XL
                   (totals 124M, 355M, 774M, 1558M);
  ch07_flops.pdf   (a) forward FLOPs per token in one block as the context
                   length n grows (d = 768): 24 d^2 for the weight matrices,
                   4 n d for attention; (b) memory needed to store one
                   block's attention weights (12 heads, 2 bytes per number).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

V, NCTX = 50257, 1024


def count(d, L):
    attn = L * (d * 3 * d + 3 * d + d * d + d)
    ffn = L * (d * 4 * d + 4 * d + 4 * d * d + d)
    ln = L * 4 * d + 2 * d
    parts = dict(tok=V * d, pos=NCTX * d, attn=attn, ffn=ffn, ln=ln)
    parts["total"] = sum(parts.values())
    return parts


models = [("small", 768, 12), ("medium", 1024, 24), ("large", 1280, 36), ("XL", 1600, 48)]
rows = [count(d, L) for _, d, L in models]
for (nm, d, L), r in zip(models, rows):
    print(nm, d, L, r["total"], {k: round(v / r["total"], 3) for k, v in r.items()})

# ------------------------------------------------------------------ params
fig, ax = lm.figure("wide", aspect=0.36)
keys = [("tok", "token embedding", lm.GOLD), ("pos", "positions", lm.GREEN),
        ("attn", "attention", lm.BLUE), ("ffn", "feed-forward", lm.ACCENT)]
for y, ((nm, d, L), r) in enumerate(zip(models, rows)):
    left = 0
    for k, lab, col in keys:
        frac = r[k] / r["total"]
        ax.barh(-y, frac, left=left, color=col, height=0.62, edgecolor="white", lw=0.8)
        if frac > 0.045:
            ax.text(left + frac / 2, -y, f"{100 * frac:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="white" if k != "tok" else lm.INK)
        left += frac
    ax.text(-0.015, -y, f"GPT-2 {nm}\n$d={d}$, $L={L}$", ha="right", va="center",
            fontsize=7.5)
    ax.text(1.015, -y, f"{r['total'] / 1e6:.0f}M", ha="left", va="center", fontsize=8,
            weight="bold")
r0, left = rows[0], 0
for k, lab, col in keys:
    frac = r0[k] / r0["total"]
    x = left + frac / 2
    if k == "pos":
        lab = "positions (<1%)"
        ax.plot([x, x], [0.33, 1.0], color=col, lw=0.8)
    ax.text(x, 1.02 if k == "pos" else 0.6, lab, color=col if k != "tok" else lm.WARN, fontsize=8, ha="center",
            va="bottom", weight="bold")
    left += frac
ax.set_xlim(0, 1)
ax.set_ylim(-3.5, 1.3)
ax.axis("off")
lm.save(fig, __file__, "ch07_params")

# ------------------------------------------------------------------ flops
d, H = 768, 12
ns = np.logspace(np.log10(64), np.log10(131072), 200)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(wspace=0.38))
lin = np.full_like(ns, 24 * d * d)
att = 4 * ns * d
a1.loglog(ns, lin, color=lm.BLUE)
a1.loglog(ns, att, color=lm.CORAL)
a1.loglog(ns, lin + att, color=lm.INK, lw=1.0, ls=(0, (3, 2)))
nx = 6 * d
a1.axvline(nx, color=lm.GRAY, lw=0.6, ls=":")
a1.scatter([nx], [24 * d * d], color=lm.INK, s=14, zorder=4)
a1.text(70, 1.1e7, "weight matrices:\n$24d^2$", color=lm.BLUE, fontsize=8, va="top")
a1.text(1.5e4, 4.5e6, "attention: $4nd$", color=lm.CORAL, fontsize=8, ha="left")
lm.annotate(a1, "total", xy=(3000, 24 * d * d + 4 * 3000 * d), xytext=(500, 8e7))
lm.annotate(a1, "equal at\n$n=6d=4608$", xy=(nx, 24 * d * d), xytext=(1.2e4, 6e5))
a1.set_xlabel("context length $n$ (tokens)")
a1.set_ylabel("FLOPs per token, one block")
a1.set_xticks([1e2, 1e3, 1e4, 1e5])
a1.set_title("(a) compute per token ($d=768$)", loc="left")
a1.set_ylim(1e5, 1e9)

mem = ns ** 2 * H * 2
a2.loglog(ns, mem, color=lm.CORAL)
for n0 in [1024, 8192, 65536]:
    m0 = n0 ** 2 * H * 2
    a2.scatter([n0], [m0], color=lm.CORAL, s=14, zorder=4)
    if m0 < 1e9:
        lab = f"{m0 / 1e6:.0f} MB"
    else:
        lab = f"{m0 / 1e9:.0f} GB"
    a2.text(n0 * 1.6, m0 / 1.8, f"$n={n0:,}$: {lab}".replace(",", "{,}"), fontsize=7.5,
            ha="left", va="top")
    print(n0, m0)
a2.set_xlabel("context length $n$ (tokens)")
a2.set_ylabel("bytes")
a2.set_xticks([1e2, 1e3, 1e4, 1e5])
a2.set_title("(b) one block's attention weights", loc="left")
a2.set_ylim(1e5, 1e12)
a2.text(80, 3e10, "slope 2: double $n$,\nquadruple the memory", fontsize=7.5,
        color=lm.GRAY, style="italic")
lm.save(fig, __file__, "ch07_flops")
