"""Ch 8 (margin): wrong answer keys put a ceiling on an honest score.

A K = 4 choice benchmark in which a fraction eps = 0.05 of answer keys are
wrong. A model that answers correctly with probability a, and otherwise
picks one of the K - 1 wrong options uniformly, scores
a (1 - eps) + (1 - a) eps / (K - 1). Scores above 1 - eps (shaded) are
reachable only by matching the wrong keys, e.g. by having memorised them.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, ax = lm.figure(1.5, aspect=1.0)
eps, K = 0.05, 4
a = np.linspace(0.5, 1, 100)
m = a * (1 - eps) + (1 - a) * eps / (K - 1)
ax.axhspan(1 - eps, 1.0, color=lm.CORAL, alpha=0.15, lw=0)
ax.text(0.52, 0.975, "memorised keys?", fontsize=7.6, color=lm.CORAL, va="center")
ax.plot([0.5, 1], [0.5, 1], color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.plot(a, m, color=lm.ACCENT, lw=1.6)
ax.text(0.70, 0.60, "honest\nscore", fontsize=7.6, color=lm.ACCENT)
ax.set_xlim(0.5, 1); ax.set_ylim(0.5, 1)
ax.set_xticks([0.5, 0.75, 1]); ax.set_yticks([0.5, 0.75, 0.95])
ax.tick_params(labelsize=7.4)
ax.set_xlabel("true accuracy", fontsize=7.8)
ax.set_ylabel("measured", fontsize=7.8)
lm.save(fig, __file__, "ch08_ceiling")
