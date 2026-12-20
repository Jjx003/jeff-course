"""Chapter 6 (margin): what Adam's step would be without bias correction.
Constant gradient g (any size), beta1 = 0.9, beta2 = 0.999. The corrected
step is exactly eta. Plotted: step / eta when neither average is corrected,
(1 - beta1^k) / sqrt(1 - beta2^k), and when only m is corrected,
1 / sqrt(1 - beta2^k)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
b1, b2 = 0.9, 0.999
k = np.unique(np.round(np.geomspace(1, 20000, 400)).astype(int))
none = (1 - b1 ** k) / np.sqrt(1 - b2 ** k)
monly = 1 / np.sqrt(1 - b2 ** k)
print("k=1:", none[0], monly[0], " peak of 'none':", none.max(), "at k =", k[none.argmax()])

fig, ax = lm.figure("margin", aspect=1.05)
ax.axhline(1, color=lm.ACCENT, lw=1.4)
ax.loglog(k, monly, color=lm.CORAL, lw=1.3)
ax.loglog(k, none, color=lm.GOLD, lw=1.3)
ax.set_xlim(1, 2e4); ax.set_ylim(0.7, 45)
ax.set_xticks([1, 10, 100, 1000, 10000])
ax.set_xticklabels(["1", "10", "$10^2$", "$10^3$", "$10^4$"])
ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"])
ax.minorticks_off()
ax.tick_params(labelsize=7.5)
ax.set_xlabel("step $k$", fontsize=8)
ax.set_ylabel("step $/\\ \\eta$", fontsize=8)
ax.text(3.0, 24, "correct $m$ only", color=lm.CORAL, fontsize=7.5)
ax.text(1.4, 1.9, "no correction", color="#a8781a", fontsize=7.5)
ax.text(4, 1.12, "both corrected", color=lm.ACCENT, fontsize=7.5)
lm.save(fig, __file__, "ch06_bias")
