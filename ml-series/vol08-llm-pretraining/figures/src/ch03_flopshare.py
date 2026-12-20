"""Chapter 3 (margin figure): how much compute attention adds on top of 6N.
Per token, the attention-score and weighted-sum operations cost about
2 * n_layer * n_ctx * d_model forward FLOPs (causal averaging), versus
2N ~ 24 * n_layer * d_model^2 for the weight matmuls, a ratio of
n_ctx / (12 d_model).  Dots: the GPT-3 model family (Brown et al. 2020,
Table 2.1), context 2048.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.75))
d = np.logspace(np.log10(600), np.log10(16000), 100)
for nctx, col, lab, yl in [(2048, A, "context 2k", 0.9), (8192, lm.CORAL, "context 8k", 0.9)]:
    ax.loglog(d, 100 * nctx / (12 * d), color=col, lw=1.3)
gpt3 = [768, 1024, 1536, 2048, 2560, 4096, 5140, 12288]
ax.loglog(gpt3, [100 * 2048 / (12 * x) for x in gpt3], "o", ms=2.6, color=A, zorder=4)
ax.text(640, 2.6, "context 2k", color=A, fontsize=7.6)
ax.text(1900, 48, "context 8k", color=lm.CORAL, fontsize=7.6)
ax.text(4300, 0.68, "GPT-3\n175B", color=A, fontsize=7.4)
ax.set_xlabel("width $d_{\\mathrm{model}}$", labelpad=1, fontsize=7.8)
ax.set_ylabel("extra FLOPs (%)", labelpad=1, fontsize=7.8)
ax.tick_params(labelsize=7.4)
ax.set_ylim(0.6, 150)
lm.save(fig, __file__, "ch03_flopshare")
