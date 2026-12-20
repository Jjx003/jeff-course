"""Ch05: why DQN needs a target network (synthetic experiment, CartPole).

Same NumPy DQN agent (64-64 ReLU MLP, Huber loss, Adam 1e-3, replay of
20,000 transitions, batch 32, gamma = 0.99), trained for 20,000 steps,
with and without a target network (copied every 500 steps). Four seeds each.
(a) the average predicted max_a Q(s,a) over each sampled minibatch;
(b) returns of the training episodes.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")
import ch05_common as C

SEEDS, STEPS = range(4), 20000
runs = {}
for name, kw in [("with", {}), ("without", dict(use_target=False))]:
    runs[name] = [C.train_dqn(s, steps=STEPS, log_q=True, **kw) for s in SEEDS]
    for s, (e, r, q) in zip(SEEDS, runs[name]):
        print(f"{name:8s} seed {s}: final Q {q[-1,1]:.3g}, max Q {q[:,1].max():.3g}, "
              f"mean return last 20 eps {r[-20:].mean():.1f}, best {r.max():.0f}")

col = {"with": lm.ACCENT, "without": lm.CORAL}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6))
fig.subplots_adjust(wspace=0.3)
for name in runs:
    for e, r, q in runs[name]:
        a1.plot(q[:, 0] / 1000, np.maximum(q[:, 1], 0.1), color=col[name], lw=1.0, alpha=0.8)
a1.set_yscale("log")
a1.axhline(100, color=lm.GRAY, ls=(0, (3, 2)), lw=0.9)
a1.text(19.6, 140, "largest possible value, $1/(1-\\gamma) = 100$", fontsize=7.2,
        color=lm.GRAY, ha="right", va="bottom")
a1.text(13.5, 3e5, "without target network", color=lm.CORAL, fontsize=8, ha="center")
a1.text(12.5, 2.0, "with target network", color=lm.ACCENT, fontsize=8, ha="center")
a1.set_xlim(0, 20)
a1.set_ylim(0.1, 3e8)
a1.set_xlabel("environment steps (thousands)")
a1.set_ylabel("predicted value, avg. $\\max_a Q(s,a)$")
a1.set_title("(a) what the network believes", fontsize=8.5)

grid = np.arange(0, STEPS + 1, 200)
def running_mean(r, k=10):
    c = np.cumsum(np.insert(r, 0, 0.0))
    n = np.minimum(np.arange(1, len(r) + 1), k)
    return (c[1:] - c[np.arange(1, len(r) + 1) - n]) / n
for name in runs:
    # each seed: mean return of its 10 most recent finished episodes
    cs = np.array([C.smooth_curve(e, running_mean(r), grid) for e, r, q in runs[name]])
    for c in cs:
        a2.plot(grid / 1000, c, color=col[name], lw=0.6, alpha=0.35)
    a2.plot(grid / 1000, np.median(cs, 0), color=col[name], lw=1.8)
a2.axhline(500, color=lm.GRAY, ls=(0, (3, 2)), lw=0.9)
a2.text(0.4, 512, "episode cap (500 steps)", fontsize=7.2, color=lm.GRAY, va="bottom")
a2.text(19.6, 40, "without", color=lm.CORAL, fontsize=8, ha="right")
a2.text(8.0, 300, "with", color=lm.ACCENT, fontsize=8, ha="right")
a2.set_xlim(0, 20)
a2.set_ylim(0, 560)
a2.set_xlabel("environment steps (thousands)")
a2.set_ylabel("episode return (mean of last 10)")
a2.set_title("(b) what it actually achieves", fontsize=8.5)
lm.save(fig, __file__, "ch05_target")
