"""Chapter 1: returns, computed backwards with G_t = R_{t+1} + gamma G_{t+1}.
(a) a 40-move game with a single +1 reward for winning at the very end:
    with gamma < 1 the return seen from earlier moves is smaller.
(b) the clean bridge crossing from the gridworld (five -1 steps, then +10),
    gamma = 0.9: the worked example of the text."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT


def returns(r, g):
    G = np.zeros(len(r) + 1)            # G[T] = 0 at the end of the episode
    for t in range(len(r) - 1, -1, -1):
        G[t] = r[t] + g * G[t + 1]       # r[t] holds R_{t+1}
    return G


fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
fig.subplots_adjust(wspace=0.3)

T = 40
r = np.zeros(T); r[-1] = 1.0
t = np.arange(T)
a1.bar(t + 1, r, width=0.6, color=lm.GREEN, alpha=0.45, lw=0)
for g, col, y in [(1.0, lm.GRAY, 1.06), (0.97, ACC, 0.45), (0.9, lm.CORAL, 0.12)]:
    G = returns(r, g)[:T]
    a1.plot(t, G, "o", color=col, ms=2.6)
    a1.text(1, y, rf"$\gamma={g:g}$", color=col, fontsize=8, va="bottom")
lm.annotate(a1, "the only reward:\n$R_{40}=+1$ for winning", xy=(39.6, 0.9), xytext=(7, 0.7), color=lm.INK)
a1.set_xlim(-1, 41.5); a1.set_ylim(0, 1.2)
a1.set_xlabel("time step $t$")
a1.set_ylabel("return $G_t$")
a1.set_title("(a) a game won on the last move", fontsize=8.5)

r = np.array([-1, -1, -1, -1, -1, 10.0])
G = returns(r, 0.9)
print("bridge returns:", np.round(G, 4))
tt = np.arange(len(r))
a2.axhline(0, color="#999999", lw=0.6)
a2.bar(tt + 1, r, width=0.42, color=[lm.CORAL] * 5 + [lm.GREEN], alpha=0.55, lw=0)
a2.plot(tt, G[:-1], "-o", color=ACC, ms=3.8, lw=1.1)
for i in range(len(r)):
    a2.text(i - 0.05, G[i] + 0.55, f"{G[i]:.2f}" if i < 5 else "10", color=ACC, fontsize=7,
            ha="center", va="bottom")
a2.text(6.0, 10.25, "$R_6$", fontsize=7.5, ha="center", va="bottom", color="#24713C")
a2.text(3.0, -1.55, "$R_1,\\dots,R_5=-1$", fontsize=7.5, ha="center", va="top", color=lm.CORAL)
a2.annotate("", xy=(0.2, 11.4), xytext=(4.4, 11.4),
            arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.9))
a2.text(2.3, 11.75, "computed right to left", fontsize=7.5, ha="center", color=lm.GRAY)
a2.set_xlim(-0.6, 6.6); a2.set_ylim(-3, 13)
a2.set_xticks(range(7))
a2.set_xlabel("time step $t$")
a2.set_title(r"(b) the clean bridge crossing, $\gamma=0.9$", fontsize=8.5)
lm.save(fig, __file__, "ch01_backward")
