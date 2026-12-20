"""Ch 3: fitting Bradley-Terry strengths by maximum likelihood.

Three responses A, B, C; 10 comparisons per pair: A beat B 7 times, B beat C
6 times, A beat C 8 times. Fix r_C = 0. (a) Contours of the negative
log-likelihood over (r_A, r_B), the gradient-descent path (learning rate
0.05 on the summed NLL, from the origin; dots every step for the first 12
steps, then every 10), and the maximum-likelihood point. (b) Observed win
rates vs. the fitted model's probabilities.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda z: 1 / (1 + np.exp(-z))
W = np.array([[0, 7, 8], [3, 0, 6], [2, 4, 0]])


def nll(rA, rB):
    r = [rA, rB, 0.0]
    tot = 0.0
    for i in range(3):
        for j in range(3):
            if W[i, j]:
                tot = tot - W[i, j] * np.log(sig(r[i] - r[j]))
    return tot


r = np.zeros(3)
path = [r[:2].copy()]
for t in range(400):
    P = sig(r[:, None] - r[None, :])
    g = -(W.sum(1) - ((W + W.T) * P).sum(1))
    r[:2] -= 0.05 * g[:2]
    path.append(r[:2].copy())
path = np.array(path)
rhat = path[-1]
print("MLE", rhat, "NLL", nll(*rhat), "steps to |dr|<1e-3:",
      np.argmax(np.linalg.norm(path - rhat, axis=1) < 1e-3))

fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.34))
A, B = np.meshgrid(np.linspace(-0.6, 2.6, 300), np.linspace(-1.0, 1.6, 300))
Z = nll(A, B)
lev = nll(*rhat) + np.array([0.15, 0.5, 1, 2, 3.5, 5.5, 8, 11])
a1.contourf(A, B, Z, levels=np.r_[nll(*rhat), lev, 60], cmap=lm.cmap(), alpha=0.75)
a1.contour(A, B, Z, levels=lev, colors=lm.ACCENT, linewidths=0.5, alpha=0.6)
show = list(range(0, 13)) + list(range(20, 120, 10))
a1.plot(path[:120, 0], path[:120, 1], color=lm.CORAL, lw=1.1)
a1.scatter(path[show, 0], path[show, 1], s=9, color=lm.CORAL, zorder=3, edgecolor="white", lw=0.4)
a1.scatter(*rhat, marker="*", s=110, color=lm.GOLD, edgecolor=lm.INK, lw=0.5, zorder=4)
a1.text(rhat[0] + 0.1, rhat[1] + 0.12, f"MLE ({rhat[0]:.2f}, {rhat[1]:.2f})", fontsize=7.5)
a1.text(0.04, -0.17, "start", fontsize=7.5, color=lm.CORAL)
lm.annotate(a1, "B dips first:\nA's big win over C\nis explained first", xy=path[3], xytext=(0.95, -0.85),
            color=lm.CORAL)
a1.set_xlabel("$r_A$")
a1.set_ylabel("$r_B$")
a1.set_xlim(-0.6, 2.6)
a1.set_ylim(-1.0, 1.6)
a1.set_title("(a) the likelihood landscape ($r_C = 0$)", loc="left", fontsize=8.5)

pairs = [("A vs B", 0, 1), ("B vs C", 1, 2), ("A vs C", 0, 2)]
rr = np.array([rhat[0], rhat[1], 0.0])
for k, (lab, i, j) in enumerate(pairs):
    obs = W[i, j] / (W[i, j] + W[j, i])
    fit = sig(rr[i] - rr[j])
    y = 2 - k
    a2.plot([obs, fit], [y, y], color=lm.GRAY, lw=0.8)
    a2.scatter(obs, y, s=34, facecolor="white", edgecolor=lm.INK, lw=1.0, zorder=3)
    a2.scatter(fit, y, s=30, color=lm.ACCENT, zorder=4)
    a2.text(fit, y + 0.3, f"{fit:.3f}", fontsize=7, color=lm.ACCENT, ha="center")
    a2.text(obs, y - 0.42, f"{obs:.1f}", fontsize=7, color=lm.INK, ha="center")
a2.scatter([], [], s=34, facecolor="white", edgecolor=lm.INK, label="observed")
a2.scatter([], [], s=30, color=lm.ACCENT, label="Bradley\u2013Terry fit")
a2.legend(loc="lower left", fontsize=7.5, handletextpad=0.2)
a2.set_xlim(0.55, 0.85)
a2.set_ylim(-1.6, 2.6)
a2.set_yticks([2, 1, 0])
a2.set_yticklabels([p[0] for p in pairs])
a2.tick_params(axis="y", length=0)
a2.spines["left"].set_visible(False)
a2.set_xticks([0.6, 0.7, 0.8])
a2.set_xlabel("probability the first beats the second")
a2.set_title("(b) a compromise between three facts", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_landscape")
