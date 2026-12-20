"""Ch06: vanilla policy gradient vs PPO on CartPole (NumPy, seeded).

Policy: linear softmax over the two pushes; critic: 4-32-1 tanh network.
Batches of 8 parallel CartPoles x 256 steps = 2048 steps; GAE (gamma = 0.99,
lambda = 0.95) advantages, normalised per batch; Adam for both networks.
(a) Vanilla policy gradient: ONE policy step per batch, at three step sizes.
(b) PPO-style: 20 epochs of minibatch steps per batch at a large step size
    (0.3), with and without the clip (epsilon = 0.2).
Curves: average return of episodes finishing in each 5,000-step window;
thin lines are individual seeds (5 per setting), thick lines the median.
Runtime: about a minute.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch06_common as C
lm.setup(accent="0E6251")

TOTAL, W, SEEDS = 150_000, 5_000, 5
edges = np.arange(0, TOTAL + W, W)


def curve(x, y):
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        m = (x > edges[i]) & (x <= edges[i + 1])
        if m.any():
            out[i] = y[m].mean()
    # carry the last value forward through windows with no finished episode
    for i in range(1, len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1]
    return out


settings = {
    "pg_small": dict(method="pg", lr=0.03),
    "pg_mid": dict(method="pg", lr=0.3),
    "pg_big": dict(method="pg", lr=3.0),
    "ppo_noclip": dict(method="ppo", lr=0.3, epochs=20, clip=1e9),
    "ppo_clip": dict(method="ppo", lr=0.3, epochs=20, clip=0.2),
}
res = {}
with np.errstate(divide="ignore"):
    for k, kw in settings.items():
        res[k] = np.array([curve(*C.train(seed=s, total_steps=TOTAL, **kw)) for s in range(SEEDS)])
        print(k, "median final:", np.median(res[k][:, -6:].mean(1)).round(0),
              "per seed:", res[k][:, -6:].mean(1).round(0))

xc = (edges[:-1] + edges[1:]) / 2 / 1000
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55), sharey=True)
fig.subplots_adjust(wspace=0.12)


def draw(ax, key, color, label, xy, xyt):
    for row in res[key]:
        ax.plot(xc, row, color=color, lw=0.6, alpha=0.35)
    med = np.median(res[key], axis=0)
    ax.plot(xc, med, color=color, lw=1.9)
    lm.annotate(ax, label, xy=xy, xytext=xyt, color=color)


draw(a1, "pg_small", lm.GRAY, "step 0.03: steady but slow", (118, 118), (62, 22))
draw(a1, "pg_mid", lm.ACCENT, "step 0.3", (40, 400), (8, 450))
draw(a1, "pg_big", lm.CORAL, "step 3: lurches, then collapses", (100, 215), (40, 555))
draw(a2, "ppo_noclip", lm.CORAL, "no clip", (68, 175), (85, 555))
lm.annotate(a2, "one run dies (stuck near 10)", xy=(118, 12), xytext=(62, 45), color=lm.CORAL)
draw(a2, "ppo_clip", lm.ACCENT, "with clip", (30, 400), (8, 470))
for ax, t in ((a1, "(a) vanilla policy gradient, one step per batch"),
              (a2, "(b) 20 epochs per batch, step 0.3")):
    ax.axhline(500, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(0, TOTAL / 1000); ax.set_ylim(0, 610); ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.set_xlabel("environment steps (thousands)")
    ax.set_title(t, fontsize=8.5, loc="left")
a1.set_ylabel("episode return")
lm.save(fig, __file__, "ch06_cartpole")
