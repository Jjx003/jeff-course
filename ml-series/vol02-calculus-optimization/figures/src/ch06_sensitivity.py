"""The multiplier is the slope of the optimal value as the constraint is loosened."""
import numpy as np
from ch06_common import lm, S5, MUSTAR, label, white_halo

fig, ax = lm.figure("margin", aspect=0.9)
c = np.linspace(0.05, 5, 300)
p = (S5 - np.sqrt(c)) ** 2
ax.plot(c, p, color=lm.ACCENT, lw=1.6)
cc = np.linspace(0.2, 2.2, 10)
ax.plot(cc, (S5 - 1) ** 2 - MUSTAR * (cc - 1), color=lm.CORAL, lw=1.0)
ax.plot(1, (S5 - 1) ** 2, "o", color=lm.GOLD, mec="white", ms=5, zorder=5)
ax.text(1.5, 2.6, r"slope $-\mu^*$", color=lm.CORAL, fontsize=7.5)
ax.set_xlabel(r"radius$^2$ $c$", fontsize=7.5, labelpad=1)
ax.set_ylabel(r"best value $p^*(c)$", fontsize=7.5, labelpad=1)
ax.set_xticks([0, 1, 3, 5]); ax.set_yticks([0, 2, 4])
ax.tick_params(labelsize=7)
ax.set_xlim(0, 5.2); ax.set_ylim(-0.1, 4.6)
lm.save(fig, __file__, "ch06_sensitivity")
