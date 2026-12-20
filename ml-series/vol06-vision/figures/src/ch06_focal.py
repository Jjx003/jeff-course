"""Chapter 6 (margin): the focal loss -(1 - p_t)^gamma log p_t against the
probability p_t of the correct answer, for gamma = 0 (cross-entropy) and
gamma = 2 (the RetinaNet default). Computed directly from the formula."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="AF601A")
p = np.linspace(0.01, 1, 400)
fig, ax = lm.figure("margin", aspect=0.95)
for g, col, lab, xy in [(0, lm.GRAY, r"$\gamma=0$", (0.13, 2.45)),
                        (2, lm.ACCENT, r"$\gamma=2$", (0.61, 0.15))]:
    ax.plot(p, -(1 - p) ** g * np.log(p), color=col, lw=1.5 if g else 1.1,
            ls="-" if g else (0, (3, 2)))
    ax.text(*xy, lab, color=col, fontsize=8.5)
ax.axvspan(0.6, 1.0, color=lm.ACCENT, alpha=0.08, lw=0)
ax.text(0.8, 2.75, "easy", ha="center", va="top", fontsize=8, color=lm.INK)
ax.set_xlim(0, 1); ax.set_ylim(0, 3)
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 1, 2, 3])
ax.tick_params(labelsize=8)
ax.set_xlabel("$p_t$", fontsize=8.5); ax.set_ylabel("loss", fontsize=8.5)
lm.save(fig, __file__, "ch06_focal")
print("FL at 0.3, 0.99 (gamma 2):", -(0.7) ** 2 * np.log(0.3), -(0.01) ** 2 * np.log(0.99))
