"""Ch08: why model predictive control replans at every step.

The point mass of ch08_cem (position x, velocity v, dt = 0.1, acceleration
3 * a with a in [-1, 1]^2) must get from (0, 0) to rest at the goal (4, 0).
The planner's model is that point mass exactly; the real world adds a steady
crosswind, an extra acceleration of WIND in the +y direction, that the model
knows nothing about.
Both agents plan with CEM (400 samples, 40 elites, 8 iterations, H = 30;
warm-started replans begin with a narrower spread, 0.3 instead of 0.6).
  * open loop: plan once at t = 0 and execute all 30 actions blindly;
  * MPC: replan from the real state at every step (warm-started from the
    previous plan shifted by one step) and execute only the first action;
    it is run for 40 steps.
Seed 0.

ch08_mpc : real paths of both agents, with a few of MPC's imagined plans
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
H, N, NE, ITERS, DT, STEPS = 30, 400, 40, 8, 0.1, 30
MPC_STEPS = 40
GOAL = np.array([4.0, 0.0])
WIND = np.array([0.0, 0.5])
rng = np.random.default_rng(0)


def model_rollout(x0, v0, A):
    """The planner's model (no wind). A: (n, H, 2) -> positions, final v."""
    A = np.clip(A, -1, 1)
    n = len(A)
    x, v = np.tile(x0, (n, 1)), np.tile(v0, (n, 1))
    xs = [x]
    for t in range(A.shape[1]):
        v = v + DT * 3.0 * A[:, t]
        x = x + DT * v
        xs.append(x)
    return np.stack(xs, 1), v


def cost(X, v, A):
    d = np.linalg.norm(X - GOAL, axis=-1)
    return (0.1 * (d ** 2).sum(1) + 5 * d[:, -1] ** 2
            + 0.01 * (np.clip(A, -1, 1) ** 2).sum((1, 2)) + 2 * (v ** 2).sum(1))


def cem(x0, v0, mu, sd0=0.6):
    sd = sd0 * np.ones_like(mu)
    for _ in range(ITERS):
        A = mu + sd * rng.standard_normal((N,) + mu.shape)
        X, v = model_rollout(x0, v0, A)
        el = np.argsort(cost(X, v, A))[:NE]
        mu, sd = A[el].mean(0), A[el].std(0) + 1e-3
    return mu


def real_step(x, v, a):
    v = v + DT * (3.0 * np.clip(a, -1, 1) + WIND)
    return x + DT * v, v


# open loop: one plan, executed blindly
x, v = np.zeros(2), np.zeros(2)
plan0 = cem(x, v, np.zeros((H, 2)))
imagined0 = model_rollout(x, v, plan0[None])[0][0]
ol = [x]
for t in range(STEPS):
    x, v = real_step(x, v, plan0[t])
    ol.append(x)
ol = np.array(ol)

# MPC: replan every step, execute the first action
x, v = np.zeros(2), np.zeros(2)
mu = np.zeros((H, 2))
mp, plans = [x], {}
for t in range(MPC_STEPS):
    mu = cem(x, v, mu, 0.6 if t == 0 else 0.3)
    if t in (0, 6, 12, 18):
        plans[t] = model_rollout(x, v, mu[None])[0][0]
    x, v = real_step(x, v, mu[0])
    mp.append(x)
    mu = np.vstack([mu[1:], mu[-1:]])          # warm start: shift by one step
mp = np.array(mp)

print(f"open loop: model predicted end {imagined0[-1].round(2)}, real end {ol[-1].round(2)}, "
      f"miss {np.linalg.norm(ol[-1] - GOAL):.2f}")
print(f"MPC: after 30 steps {mp[30].round(2)} (miss {np.linalg.norm(mp[30] - GOAL):.2f}); "
      f"after {MPC_STEPS} steps {mp[-1].round(2)} (miss {np.linalg.norm(mp[-1] - GOAL):.2f})")

fig, ax = lm.figure("text", aspect=0.5)
for t, P in plans.items():
    ax.plot(P[:, 0], P[:, 1], color=lm.GRAY, lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
    ax.plot(*P[0], "o", ms=3.2, color=lm.GRAY, zorder=3)
ax.plot(ol[:, 0], ol[:, 1], color=lm.CORAL, lw=1.8, zorder=4)
ax.plot(ol[-1, 0], ol[-1, 1], "o", ms=4, color=lm.CORAL, zorder=4)
ax.plot(mp[:, 0], mp[:, 1], color=ACC, lw=1.8, zorder=5)
ax.plot(0, 0, "o", ms=5, color=lm.INK, zorder=6)
ax.plot(*GOAL, "*", ms=11, color=lm.GOLD, mec="#9A6F0E", mew=0.5, zorder=6)
for xw in (0.3, 0.9, 1.5):                      # wind arrows
    ax.annotate("", xy=(xw, 2.35), xytext=(xw, 1.75),
                arrowprops=dict(arrowstyle="-|>", color="#AEB6BF", lw=1.0))
ax.text(1.9, 2.05, "a crosswind the\nmodel doesn't know", fontsize=7.6, color="#6B7078",
        va="center", ha="left")
ax.text(ol[-1, 0] + 0.18, ol[-1, 1] + 0.05, "open loop: plan once,\nexecute all 30 actions",
        fontsize=7.8, color=lm.CORAL, va="top", ha="left")
lm.annotate(ax, "MPC: replan every step,\nexecute only the first action", xy=(4.08, 0.3),
            xytext=(4.45, 1.0), color=ACC)
lm.annotate(ax, "imagined plans\n(model, no wind)", xy=(1.6, -0.05), xytext=(1.15, -0.95),
            color="#6B7078")
ax.text(0, -0.17, "start", fontsize=7.6, ha="center", va="top")
ax.text(GOAL[0] + 0.05, -0.2, "goal", fontsize=7.6, ha="center", va="top")
ax.set_xlim(-0.35, 7.75)
ax.set_ylim(-1.2, 2.8)
ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(True); sp.set_color("#D0D3D8"); sp.set_linewidth(0.6)
lm.save(fig, __file__, "ch08_mpc")
