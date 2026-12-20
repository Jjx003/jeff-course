"""Chapter 3: gradient play on the simplest two-player game, V(x, y) = x y
(Figure ch03_spiral).

x (the 'generator') takes gradient-descent steps on V, y (the
'discriminator') takes gradient-ascent steps, learning rate eta = 0.15,
starting from (1, 0).  The only equilibrium is (0, 0).
  (a) the field of update directions (-y, x) and two trajectories:
      simultaneous updates (spiral outward) and alternating updates
      (y uses the freshly updated x; stays on a closed loop).
  (b) distance from the equilibrium against step number, with the exact
      growth factor sqrt(1 + eta^2) per simultaneous step (dashed).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
eta, T = 0.15, 60


def play(alternate):
    x, y = 1.0, 0.0
    path = [(x, y)]
    for _ in range(T):
        if alternate:
            x = x - eta * y
            y = y + eta * x
        else:
            x, y = x - eta * y, y + eta * x
        path.append((x, y))
    return np.array(path)


sim, alt = play(False), play(True)
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                        gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
ax = axs[0]
g = np.linspace(-2.2, 2.2, 13)
X, Y = np.meshgrid(g, g)
ax.quiver(X, Y, -Y, X, color="#C8CCD2", width=0.006, scale=28, headwidth=4)
ax.plot(sim[:, 0], sim[:, 1], "-o", color=lm.ACCENT, ms=1.8, lw=0.9)
ax.plot(alt[:, 0], alt[:, 1], "-", color=lm.BLUE, lw=1.3)
ax.plot([0], [0], marker="*", ms=8, color=lm.GOLD, mec=lm.INK, mew=0.4, zorder=5)
ax.plot([1], [0], "o", ms=3.5, color=lm.INK, zorder=5)
ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.set_aspect("equal")
ax.set_xlabel("$x$ (minimises $xy$)", labelpad=1)
ax.set_ylabel("$y$ (maximises $xy$)", labelpad=1)
ax.text(0.45, -2.25, "simultaneous", color=lm.ACCENT, fontsize=7.5)
ax.text(-0.72, -0.45, "alternating", color=lm.BLUE, fontsize=7)
lm.annotate(ax, "start", (1.04, -0.04), (1.72, -0.75), color=lm.INK)
ax.set_title("(a) the players circle", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
t = np.arange(T + 1)
ax.plot(t, np.hypot(*sim.T), color=lm.ACCENT)
ax.plot(t, (1 + eta ** 2) ** (t / 2), color=lm.INK, lw=0.8, ls="--")
ax.plot(t, np.hypot(*alt.T), color=lm.BLUE)
ax.set_xlim(0, T); ax.set_ylim(0, 2.1)
ax.set_xlabel("step", labelpad=1)
ax.set_ylabel("distance from equilibrium", labelpad=1)
ax.text(36, 1.28, "simultaneous", color=lm.ACCENT, fontsize=7.5, rotation=19)
lm.annotate(ax, "$(1+\\eta^2)^{t/2}$", (48, (1 + eta**2) ** 24), (22, 1.95), color=lm.INK)
ax.text(30, 0.72, "alternating: bounded,\nbut never converges", color=lm.BLUE, fontsize=7.5, linespacing=1.0)
ax.set_title("(b) and drift apart", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch03_spiral")
