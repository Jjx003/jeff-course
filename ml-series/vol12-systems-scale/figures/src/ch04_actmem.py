"""Chapter 4, Section 3: activation memory of a Transformer.

Shape of a 7B-class model: d = 4096, L = 32 layers, h = 32 heads (head
dimension 128).  Stored activations per layer (GPT-style layer with dropout,
16-bit activations, 1-byte dropout masks; Korthikanti et al. 2022):
    s*b*d*34  +  5*h*s^2*b   bytes.
(a) per layer, per sequence (b = 1), as a function of sequence length s.
(b) whole model (32 layers), s = 2048, as a function of micro-batch size b,
    compared with the 16 bytes/parameter of model states for N = 7e9.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
d, L, h = 4096, 32, 32
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(wspace=0.38))
s = np.linspace(0, 8192, 400)
lin = 34 * s * d / 1e9
quad = 5 * h * s**2 / 1e9
a1.fill_between(s, 0, lin, color=lm.BLUE, alpha=0.85, lw=0)
a1.fill_between(s, lin, lin + quad, color=lm.CORAL, alpha=0.8, lw=0)
a1.plot(s, lin + quad, color=lm.INK, lw=0.8)
sx = 34 * d / (5 * h)
a1.axvline(sx, color="#666666", lw=0.7, ls=":")
a1.text(sx + 120, 9.6, f"$s = {sx:.0f}$:\nthe two parts\nare equal", fontsize=7.4, va="top", color="#444444")
lm.annotate(a1, "$34\\,sbd$ (grows like $s$)", xy=(3000, 0.25), xytext=(1050, 5.0), color=lm.BLUE)
a1.text(6700, 3.2, "$5\\,hs^2b$\n(grows like $s^2$)", ha="center", fontsize=7.8, color="white")
a1.set_xlim(0, 8192); a1.set_ylim(0, 12.5)
a1.set_xticks([0, 2048, 4096, 6144, 8192])
a1.set_xlabel("sequence length $s$ (tokens)")
a1.set_ylabel("GB per layer, one sequence")
a1.set_title("(a) one layer's stored activations", loc="left", fontsize=8.5)

b = np.arange(0, 9)
s0 = 2048
full = L * (34 * s0 * b * d + 5 * h * s0**2 * b) / 1e9
nosq = L * (34 * s0 * b * d) / 1e9
a2.axhline(112, color=lm.PURPLE, lw=1.4)
a2.text(8.2, 116, "model states: 112 GB", fontsize=7.4, color=lm.PURPLE, ha="right", va="bottom")
a2.axhline(80, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)))
a2.text(0.2, 83, "80 GB", fontsize=7.4, color="#666666")
a2.plot(b, full, "o-", color=lm.CORAL, ms=3.5)
a2.plot(b, nosq, "o-", color=lm.BLUE, ms=3.5)
a2.text(5.6, full[6] + 4, "all activations", color=lm.CORAL, fontsize=7.8, ha="right")
a2.text(5.6, 36, "without the\n$s^2$ part", color=lm.BLUE, fontsize=7.8, ha="left", va="top")
a2.set_xlim(0, 8.3); a2.set_ylim(0, 260)
a2.set_xticks(range(0, 9))
a2.set_xlabel("micro-batch size $b$ (sequences of 2048 tokens)")
a2.set_ylabel("GB, all 32 layers")
a2.set_title("(b) the whole model", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_actmem")
print(full, nosq, sx)
