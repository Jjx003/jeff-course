"""Chapter 3: the saturating and non-saturating generator losses
(Figure ch03_saturate).

Horizontal axis: the discriminator's verdict on a fake, D(G(z)) = sigma(a),
where a is the discriminator's logit.
  (a) the two generator losses: log(1 - D)  (minimax, 'saturating') and
      -log D  (non-saturating).  Both decrease as D rises.
  (b) the size of the gradient each loss sends back through the logit a:
      |d/da log(1 - sigma(a))| = D  and  |d/da (-log sigma(a))| = 1 - D.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
d = np.linspace(0.002, 0.998, 600)
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.0),
                        gridspec_kw=dict(wspace=0.38))
for ax in axs:
    ax.axvspan(0, 0.12, color=lm.GOLD, alpha=0.14, lw=0)
ax = axs[0]
ax.plot(d, np.log(1 - d), color=lm.BLUE)
ax.plot(d, -np.log(d), color=lm.ACCENT)
ax.axhline(0, color="#BBBBBB", lw=0.5)
ax.set_ylim(-4.2, 4.2); ax.set_xlim(0, 1)
ax.set_xlabel("$D(G(\\mathbf{z}))$", labelpad=1)
ax.set_ylabel("generator loss", labelpad=1)
ax.text(0.33, 2.35, "$-\\log D$\n(non-saturating)", color=lm.ACCENT, fontsize=7.5, linespacing=1.0)
ax.text(0.22, -2.9, "$\\log(1-D)$\n(minimax)", color=lm.BLUE, fontsize=7.5, linespacing=1.0)
ax.set_title("(a) the two losses", fontsize=8.5, loc="left", pad=3)
ax.text(0.015, -3.9, "early\ntraining", color=lm.WARN, fontsize=7, linespacing=1.0)

ax = axs[1]
ax.plot(d, d, color=lm.BLUE)
ax.plot(d, 1 - d, color=lm.ACCENT)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.set_xlabel("$D(G(\\mathbf{z}))$", labelpad=1)
ax.set_ylabel("gradient size at the logit", labelpad=1)
ax.text(0.27, 0.93, "$\\log(1-D)$: size $D$", color=lm.BLUE, fontsize=7.5)
ax.text(0.98, 0.42, "$-\\log D$:\nsize $1-D$", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom", linespacing=1.0)
ax.plot([0.01], [0.01], "o", ms=3.5, color=lm.BLUE)
ax.plot([0.01], [0.99], "o", ms=3.5, color=lm.ACCENT)
lm.annotate(ax, "almost no signal", (0.015, 0.015), (0.2, 0.05), color=lm.BLUE)
ax.set_title("(b) the push each one gives", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch03_saturate")
