"""Ch05 (margin): squared loss vs Huber loss (kappa = 1) of the TD error, and their slopes."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

d = np.linspace(-3, 3, 401)
sq = 0.5 * d ** 2
hub = np.where(abs(d) <= 1, 0.5 * d ** 2, abs(d) - 0.5)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(lm.WIDTHS["margin"], 2.55), sharex=True)
fig.subplots_adjust(hspace=0.25)
a1.plot(d, sq, color=lm.GRAY, lw=1.3)
a1.plot(d, hub, color=lm.ACCENT, lw=1.7)
a1.text(-1.25, 3.6, "squared", color=lm.GRAY, fontsize=7.6)
a1.text(1.75, 0.3, "Huber", color=lm.ACCENT, fontsize=7.6)
a1.set_ylim(0, 4.5); a1.set_ylabel("loss", fontsize=7.8)
a2.plot(d, d, color=lm.GRAY, lw=1.3)
a2.plot(d, np.clip(d, -1, 1), color=lm.ACCENT, lw=1.7)
a2.text(0.15, 2.0, "grows", color=lm.GRAY, fontsize=7.6)
a2.text(0.95, -0.15, "capped\nat 1", va="top", color=lm.ACCENT, fontsize=7.6)
a2.set_ylim(-3, 3); a2.set_ylabel("slope", fontsize=7.8)
a2.set_xlabel("TD error $\\delta$", fontsize=7.8)
for a in (a1, a2):
    a.tick_params(labelsize=7.4)
    a.axvspan(-1, 1, color=lm.ACCENT, alpha=0.07, lw=0)
lm.save(fig, __file__, "ch05_huber")
