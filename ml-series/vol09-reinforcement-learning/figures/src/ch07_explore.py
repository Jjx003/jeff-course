"""Ch07: the two exploration knobs of AlphaZero's self-play.
(a) turning visit counts N = (60, 25, 10, 5) into move probabilities
    pi(a) ~ N(a)^(1/tau) for tau = 1, 0.5 and tau -> 0.
(b), (c) one draw of Dirichlet noise over the 361 points of a Go board, with
    alpha = 0.03 (AlphaZero's value for Go) and alpha = 1, shown as 19x19
    grids (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
N = np.array([60, 25, 10, 5], float)
taus = [(1.0, lm.GRAY, r"$\tau = 1$"), (0.5, lm.PURPLE, r"$\tau = 0.5$"),
        (0.0, ACC, r"$\tau \to 0$")]
fig, axs = lm.figure("wide", aspect=0.33, ncols=3,
                     gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.28))
ax = axs[0]
x = np.arange(4)
for k, (tau, col, lab) in enumerate(taus):
    if tau == 0:
        pi = (N == N.max()).astype(float)
    else:
        pi = N ** (1 / tau); pi /= pi.sum()
    print(lab, np.round(pi, 3))
    ax.bar(x + (k - 1) * 0.27, pi, 0.25, color=col, lw=0, alpha=0.9)
    ax.text(3.35, 0.93 - 0.13 * k, lab, color=col, fontsize=8.0, ha="right")
ax.set_xticks(x)
ax.set_xticklabels([f"{int(n)}" for n in N])
ax.set_xlabel("visit count $N(s,a)$ of each move")
ax.set_ylabel(r"$\pi(a)$")
ax.set_ylim(0, 1.05)
ax.set_title("(a) temperature", fontsize=8.8, loc="left")

rng = np.random.default_rng(4)
cm = LinearSegmentedColormap.from_list("w2a", ["#FFFFFF", "#7FB8AD", ACC])
for ax, alpha, t in [(axs[1], 0.03, "(b)"), (axs[2], 1.0, "(c)")]:
    eta = rng.dirichlet(np.full(361, alpha))
    srt = np.sort(eta)[::-1]
    print("alpha", alpha, "max %.3f" % srt[0], "top-5 share %.3f" % srt[:5].sum(),
          "entries > 1/361: %d" % (eta > 1 / 361).sum())
    ax.imshow(eta.reshape(19, 19), cmap=cm, vmin=0, vmax=eta.max(), interpolation="nearest")
    for k in range(20):
        ax.axhline(k - 0.5, color="#E3E6EA", lw=0.3)
        ax.axvline(k - 0.5, color="#E3E6EA", lw=0.3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#B8BEC5"); sp.set_linewidth(0.6)
    ax.set_title(r"%s noise, $\alpha = %s$" % (t, alpha if alpha < 1 else "1"),
                 fontsize=8.8, loc="left")
    ax.set_xlabel("largest entry %.2f; top five hold %d%%" % (srt[0], round(100 * srt[:5].sum())),
                  fontsize=7.4)
lm.save(fig, __file__, "ch07_explore")
