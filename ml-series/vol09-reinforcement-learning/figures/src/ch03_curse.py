"""Ch03 (margin, d = 1..28): the curse of dimensionality. A state described by d numbers,
each chopped into 10 levels, gives 10^d states; time for ONE sweep at a
(generous) 10^9 state updates per second."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
lm.setup(accent="0E6251")

d = np.arange(1, 29)
secs = 10.0 ** d / 1e9
fig, ax = lm.figure("margin", aspect=1.05)
ax.semilogy(d, secs, "o-", color=lm.ACCENT, ms=2.5, lw=1.2)
marks = [(1, "1 s", lm.GRAY), (86400, "1 day", lm.GRAY),
         (3.156e7, "1 year", lm.GRAY), (4.35e17, "age of\nuniverse", lm.CORAL)]
for y, lab, c in marks:
    ax.axhline(y, color=c, lw=0.6, ls=":")
    ax.text(0.6, y * 1.8, lab, fontsize=7, color=c, va="bottom", linespacing=0.9)
ax.set_xlim(0, 29)
ax.set_ylim(1e-8, 1e21)
ax.set_xticks([1, 10, 20, 28])
ax.set_yticks([1e-6, 1, 1e6, 1e12, 1e18])
ax.tick_params(labelsize=7)
ax.set_xlabel("state variables $d$", fontsize=7.5, labelpad=1)
ax.set_ylabel("seconds per sweep", fontsize=7.5, labelpad=1)
for k in [9, 10, 16, 17, 18]:
    print(k, secs[k - 1], secs[k - 1] / 3.156e7, "years")
lm.save(fig, __file__, "ch03_curse")
