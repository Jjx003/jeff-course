"""Chapter 8: per-position loss on repeated random tokens (16 distinct tokens,
then the same 16 again), averaged over 1000 sequences, for the trained toy
model, the same model before the phase change (step 1000), and the trained
model with heads knocked out (their outputs set to zero)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch08_toylib as tl

lm.setup(accent="4A235A")
A = lm.ACCENT
p, log, snaps = tl.load()
half, B = 16, 1000
curves = [
    ("trained model", tl.icl_loss(p, np.random.default_rng(3), B, half), A, "-"),
    ("before the phase change (step 1000)", tl.icl_loss(snaps[1000], np.random.default_rng(3), B, half), lm.GRAY, "-"),
    ("previous-token head 1.1 removed", tl.icl_loss(p, np.random.default_rng(3), B, half, ablate=((0, 0),)), lm.BLUE, "--"),
    ("both layer-2 heads removed", tl.icl_loss(p, np.random.default_rng(3), B, half, ablate=((1, 0), (1, 1))), lm.CORAL, "--"),
]
pos = np.arange(1, 2 * half)          # predicting token at position pos (0-indexed) from pos-1
fig, ax = lm.figure("text", aspect=0.56)
ax.axvspan(half - 0.5, 2 * half - 0.5, color=lm.GOLD, alpha=0.10, lw=0)
ax.axhline(np.log(tl.V), color=lm.GRAY, lw=0.7, ls=":")
ax.text(1.0, np.log(tl.V) - 0.09, r"uniform guess, $\ln 24$", fontsize=7.5, color=lm.GRAY, va="top")
for name, y, col, ls in curves:
    ax.plot(pos, y, color=col, ls=ls, lw=1.6)
    print(name, "second-half mean", y[half - 1:].mean().round(3))
ax.text(31.3, curves[0][1][-1], "trained", color=A, fontsize=8, va="center")
ax.text(31.3, curves[1][1][-1], "before\nphase\nchange", color=lm.GRAY, fontsize=7.5, va="center")
ax.text(24.5, 4.45, "both layer-2 (induction) heads removed", color=lm.CORAL, fontsize=7.5, ha="center")
ax.text(25.0, 3.42, "previous-token head removed", color=lm.BLUE, fontsize=7.5, ha="center")
ax.text(8, 2.2, "first copy: unpredictable", ha="center", fontsize=8, color="#555")
ax.text(25.5, 2.75, "second copy: predictable\nby looking back", ha="center", fontsize=8, color="#555")
ax.set_xlim(0.5, 31.5)
ax.set_ylim(0.9, 4.9)
ax.set_xlabel("position of the predicted token")
ax.set_ylabel("loss (nats)")
lm.save(fig, __file__, "ch08_ablation")
