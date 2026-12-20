"""Chapter 8, Section 6: a mixture of experts saves FLOPs, not bytes, at serving time.

Shape of Mixtral 8x7B (published config): 32 layers, width 4096, expert FFN
width 14336 (SwiGLU, 3 matrices), 8 experts per layer, top-2 routing,
grouped-query attention with 8 KV heads, vocabulary 32000.
  expert params        3 * 4096 * 14336 = 176.2 M each, 45.1 B in all
  shared params        attention 1.34 B + embeddings 0.26 B = 1.60 B
  total 46.7 B, active per token 1.60 B + 2 * 32 * 176.2 M = 12.9 B
Weight bytes read per decode step (bf16) when a batch of B tokens is routed
independently and uniformly (an idealisation): a layer touches on average
E * (1 - (1 - k/E)^B) distinct experts.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
L, d, f, E, k = 32, 4096, 14336, 8, 2
P_exp = 3 * d * f
attn = L * (2 * d * d + 2 * d * (d // 4))
emb = 2 * 32000 * d
shared = attn + emb
total = shared + L * E * P_exp
active = shared + L * k * P_exp
print(f"expert {P_exp/1e6:.1f}M, shared {shared/1e9:.3f}B, total {total/1e9:.2f}B, active {active/1e9:.2f}B")

B = np.unique(np.round(np.geomspace(1, 256, 120)).astype(int))
touched = E * (1 - (1 - k / E) ** B)
moe = 2 * (shared + L * touched * P_exp) / 1e9
for b in (1, 2, 4, 8, 16, 32):
    t = E * (1 - (1 - k / E) ** b)
    print(f"B={b}: experts touched {t:.2f}/layer, bytes {2 * (shared + L * t * P_exp) / 1e9:.1f} GB")

fig, ax = lm.figure("text", aspect=0.55)
ax.axhline(2 * total / 1e9, color=lm.CORAL, lw=1.5, ls="--")
ax.axhline(2 * active / 1e9, color=lm.GRAY, lw=1.5, ls="--")
ax.plot(B, moe, color=lm.ACCENT, lw=2)
ax.text(1.05, 2 * total / 1e9 + 2.5, f"dense model with all {total/1e9:.1f} B parameters", color=lm.CORAL,
        fontsize=7.8)
ax.text(30, 2 * active / 1e9 + 2.5, f"dense model with {active/1e9:.1f} B parameters\n(the same FLOPs per token as the MoE)",
        color="#666666", fontsize=7.8)
ax.text(7.0, 62, "mixture of experts\n(8 experts, top-2)", color=lm.ACCENT, fontsize=8)
lm.annotate(ax, "batch of 1: only the\nchosen experts are read", xy=(1.04, moe[0] + 0.8), xytext=(2.5, 34),
            color=lm.INK)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
ax.set_ylim(0, 105)
ax.set_xlabel("tokens in the decode batch $B$")
ax.set_ylabel("weight bytes read\nper decode step (GB)")
lm.save(fig, __file__, "ch08_moe")
