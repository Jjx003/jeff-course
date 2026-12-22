"""Ch 8, off-policy: adding a constant c to every reward. On-policy (lag 0) it
changes nothing; with a sampler 16 updates stale and no correction it acts as
a drag (c>0), a push (c<0), or a catapult into the wrong arm (c=-4)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")
d = lab.cached("shift", lab.exp_shift)
cs = [(-4, lm.CORAL, "$c=-4$"), (-1, lm.ACCENT, "$c=-1$"), (0, lm.GRAY, "$c=0$"), (1, lm.BLUE, "$c=+1$")]
fig, axes = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), sharey=True,
                            gridspec_kw=dict(wspace=0.12))
for ax, lag, title in [(axes[0], 0, "(a) on-policy: fresh samples"), (axes[1], 16, "(b) sampler 16 updates stale, no correction")]:
    for c, col, lab_ in cs:
        runs = d[f"lag{lag}_c{c:+.0f}"]
        J = np.array([r["J"] for r in runs])
        t = np.arange(J.shape[1]) * 4
        for j in J:
            ax.plot(t, j, color=col, lw=0.5, alpha=0.35)
        ax.plot(t, np.median(J, 0), color=col, lw=1.8)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("update")
    ax.axhline(lab.MU.max(), color=lm.INK, lw=0.5, ls=":")
axes[0].set_ylabel("expected reward $J$")
axes[0].set_ylim(0.28, 0.72)
axes[0].text(395, 0.555, "same expected update for every $c$;\n$c=-4$ just adds noise", ha="right", fontsize=7.5, color=lm.INK)
ax = axes[1]
ax.text(60, 0.705, "$c=-1$", color=lm.ACCENT, fontsize=8, va="bottom")
ax.text(398, 0.665, "$c=0$", color=lm.GRAY, fontsize=8, ha="right", va="top")
ax.text(398, 0.61, "$c=+1$", color=lm.BLUE, fontsize=8, ha="right", va="top")
ax.text(398, 0.36, "$c=-4$: some seeds\nfreeze on a bad arm", color=lm.CORAL, fontsize=8, ha="right", va="center")
lm.save(fig, __file__, "ch08_shift")
