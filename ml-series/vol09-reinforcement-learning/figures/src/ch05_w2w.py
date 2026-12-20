"""Ch05: the smallest divergence (the "w, 2w" example; Tsitsiklis & Van Roy 1997,
popularised by Sutton & Barto).

Two states with one shared weight w: v(A) = w (feature 1), v(B) = 2w
(feature 2). A -> B with reward 0; B -> end with reward 0. True values are 0.
Semi-gradient TD(0), step size alpha = 0.1, w_0 = 1.
  off-policy: only A's transition is ever used for updates
  on-policy : A and B updated in turn, as an agent would experience them
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

alpha, n = 0.1, 60
def off(gamma):
    w = [1.0]
    for _ in range(n):
        w.append(w[-1] + alpha * (gamma * 2 * w[-1] - w[-1]) * 1)
    return np.array(w)
def on(gamma):
    w = [1.0]
    for k in range(n):
        if k % 2 == 0:   # A: target gamma * v(B)
            w.append(w[-1] + alpha * (gamma * 2 * w[-1] - w[-1]) * 1)
        else:            # B: target 0 (episode ends)
            w.append(w[-1] + alpha * (0 - 2 * w[-1]) * 2)
    return np.array(w)

for g in (0.9, 0.5, 0.4):
    print(f"off-policy gamma={g}: factor {1 + alpha*(2*g-1):.3f}, w_10={off(g)[10]:.3f}, w_50={off(g)[50]:.2f}")
print("on-policy gamma=0.9: per-episode factor", (1 + alpha * 0.8) * (1 - 4 * alpha), "w_10", on(0.9)[10])

fig, ax = lm.figure(2.75, aspect=0.78)
k = np.arange(n + 1)
ax.semilogy(k, off(0.9), color=lm.CORAL, lw=1.8)
ax.semilogy(k, off(0.5), color=lm.GOLD, lw=1.4, ls=(0, (4, 2)))
ax.semilogy(k, off(0.4), color=lm.PURPLE, lw=1.4)
ax.semilogy(k, on(0.9), color=lm.ACCENT, lw=1.8, drawstyle="steps-post")
ax.text(40, off(0.9)[40] * 1.6, "off-policy, $\\gamma=0.9$", color=lm.CORAL, fontsize=7.5,
        ha="right", va="bottom")
ax.text(59, 1.25, "off-policy, $\\gamma=0.5$", color=lm.GOLD, fontsize=7.5, ha="right")
ax.text(59, off(0.4)[59] * 0.55, "off-policy, $\\gamma=0.4$", color=lm.PURPLE, fontsize=7.5,
        ha="right", va="top")
ax.text(6, 3e-6, "on-policy, $\\gamma=0.9$", color=lm.ACCENT, fontsize=7.5)
ax.set_xlim(0, n)
ax.set_ylim(1e-7, 1e3)
ax.set_xlabel("number of updates")
ax.set_ylabel("weight $w$ (log scale)")
lm.save(fig, __file__, "ch05_w2w")
