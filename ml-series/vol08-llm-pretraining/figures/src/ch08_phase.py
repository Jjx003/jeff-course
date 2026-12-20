"""Chapter 8: the induction-head phase change in our toy Transformer.
Top: loss on held-out training-style text and on the second half of
repeated random tokens, during training.  Bottom: the best previous-token
score (layer 1) and the best induction score (layer 2) over the same steps.
All curves are logged by ch08_toylib.train() (seeded)."""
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
s = log["step"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.35), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.12))
lo, hi = 1250, 2100                      # transition window (read off the log)
for ax in (ax1, ax2):
    ax.axvspan(lo, hi, color=lm.GOLD, alpha=0.13, lw=0)

ax1.plot(s, log["icl"], color=A, lw=1.8)
ax1.plot(s, log["loss"], color=lm.GRAY, lw=1.6)
ax1.axhline(np.log(tl.V), color=lm.GRAY, lw=0.7, ls=":")
ax1.text(3950, np.log(tl.V) + 0.07, r"uniform guess, $\ln 24$", ha="right", fontsize=7.5, color=lm.GRAY)
lm.annotate(ax1, "second half of a repeated\nrandom sequence", xy=(1800, 2.66),
            xytext=(2350, 2.62), color=A, va="center")
ax1.text(3950, 1.47, "ordinary training-style text", color="#555", fontsize=8, ha="right")
ax1.set_ylabel("loss (nats / token)")
ax1.set_ylim(1.25, 4.85)
ax1.text((lo + hi) / 2, 4.68, "phase change", ha="center", fontsize=8, color=lm.WARN)

ax2.plot(s, log["prev"], color=lm.BLUE, lw=1.8)
ax2.plot(s, log["ind"], color=lm.CORAL, lw=1.8)
ax2.text(1750, 0.80, "previous-token score (best layer-1 head)", color=lm.BLUE, fontsize=8)
ax2.text(2250, 0.44, "induction score (best layer-2 head)", color=lm.CORAL, fontsize=8)
ax2.set_ylim(0, 0.9)
ax2.set_ylabel("attention on the\n\u2018right\u2019 token")
ax2.set_xlabel("training step")
ax2.set_xlim(0, 4000)
lm.annotate(ax2, "both heads appear\ntogether", xy=(1600, 0.36), xytext=(250, 0.45), color=lm.INK)
lm.save(fig, __file__, "ch08_phase")
