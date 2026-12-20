"""Ch 8: why a capability threshold needs a safety buffer (toy model).

True capability (under the best possible elicitation) grows with training
as s(x) = 100 sigma((x - 7) / 1.5), with x = log2 of training compute
(relative units). The evaluation under-elicits by delta = 10 points
(measured = s - 10). Evaluations happen at every doubling of compute
(integer x), and between two evaluations s can rise by at most
Delta = max_x [s(x + 1) - s(x)] = 100 [sigma(1/3) - sigma(-1/3)] = 16.5.
Danger threshold T = 50. Triggering when the measured score reaches
W = T - delta - Delta guarantees that safeguards arrive before s reaches T;
triggering at T itself is far too late.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
s = lambda x: 100 * sig((x - 7) / 1.5)
T, delta = 50.0, 10.0
Delta = 100 * (sig(1 / 3) - sig(-1 / 3))
W = T - delta - Delta
print("Delta %.2f  W %.2f" % (Delta, W))
x = np.linspace(2, 12, 400)
ck = np.arange(2, 13)
meas = s(ck) - delta
k_w = ck[np.argmax(meas >= W)]; k_t = ck[np.argmax(meas >= T)]
x_cross = 7 + 1.5 * np.log(T / (100 - T))
print("trigger at W: x=%d (true %.1f); at T: x=%d (true %.1f); true crosses T at %.2f"
      % (k_w, s(k_w), k_t, s(k_t), x_cross))

fig, ax = lm.figure("text", aspect=0.56)
ax.axhline(T, color=lm.CORAL, lw=1.0)
ax.text(2.1, T + 1.5, "danger threshold $T$", color=lm.CORAL, fontsize=7.6)
ax.axhline(W, color=lm.GREEN, lw=1.0, ls=(0, (4, 2)))
ax.text(11.9, W + 1.5, "warning threshold $W = T - \\delta - \\Delta$", color=lm.GREEN, fontsize=7.6, ha="right")
ax.axvspan(x_cross, k_t, color=lm.CORAL, alpha=0.10, lw=0)
ax.text(0.5 * (x_cross + k_t), 3, "past $T$,\nunprotected", ha="center", va="bottom", color=lm.CORAL, fontsize=7.3)
ax.plot(x, s(x), color=lm.INK, lw=1.6)
ax.plot(x, s(x) - delta, color=lm.ACCENT, lw=1.0, ls=(0, (2, 1.5)))
ax.plot(ck, meas, "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
lm.annotate(ax, "true capability\n(best possible elicitation)", xy=(6.6, s(6.6)), xytext=(2.4, 70))
lm.annotate(ax, "what the evaluation\nmeasures ($\\delta = 10$ lower)", xy=(10.6, s(10.6) - delta),
            xytext=(9.6, 54), color=lm.ACCENT)
ax.text(6.12, 27.5, "$\\delta$", color=lm.GRAY, fontsize=7.6)
ax.annotate("", xy=(k_w, s(k_w) - delta), xytext=(k_w, s(k_w)),
            arrowprops=dict(arrowstyle="<->", color=lm.GRAY, lw=0.7, shrinkA=0, shrinkB=0))
lm.annotate(ax, "trigger here:\nsafeguards in place\nbefore $T$ is reached", xy=(k_w, s(k_w) - delta),
            xytext=(2.2, 31), color=lm.GREEN)
lm.annotate(ax, "trigger at $T$\ninstead: too late", xy=(k_t, s(k_t) - delta), xytext=(8.6, 32),
            color=lm.CORAL)
ax.set_xlim(2, 12); ax.set_ylim(0, 100)
ax.set_xlabel("training compute ($\\log_2$, relative); dots = evaluations at each doubling")
ax.set_ylabel("capability score")
lm.save(fig, __file__, "ch08_buffer")
