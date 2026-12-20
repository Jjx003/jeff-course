"""Ch06: why the step size is dangerous in policy space.

Three-armed bandit, rewards (1.0, 0.8, 0.0); softmax policy over preferences,
started at pi = (0.1, 0.6, 0.3).
(a) Exact J along the exact gradient direction, J(h + eta g), against the
    first-order prediction J + eta |g|^2.
(b) Sampled REINFORCE (one pull per step, running-average baseline, rewards
    with N(0, 0.3^2) noise), 100 seeded runs at a small and a large step size;
    we plot the expected reward of the current policy.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

r = np.array([1.0, 0.8, 0.0])
h0 = np.log(np.array([0.1, 0.6, 0.3]))
sm = lambda h: np.exp(h - h.max()) / np.exp(h - h.max()).sum()
pi0 = sm(h0); J0 = pi0 @ r; g = pi0 * (r - J0)
print("J0", J0, "gradient", g.round(3))


def run(alpha, steps, seed):
    rng = np.random.default_rng(seed)
    h, b, out = h0.copy(), J0, [J0]
    for _ in range(steps):
        p = sm(h); a = rng.choice(3, p=p)
        R = r[a] + 0.3 * rng.normal()
        psi = -p; psi[a] += 1
        h += alpha * (R - b) * psi
        b += 0.1 * (R - b)
        out.append(sm(h) @ r)
    return np.array(out)


steps = 1500
small = np.array([run(0.3, steps, s) for s in range(100)])
large = np.array([run(10.0, steps, s) for s in range(100)])
stuck = ((large[:, -1] > 0.75) & (large[:, -1] < 0.85)).mean()
print("small: final mean", small[:, -1].mean().round(3), "best", (small[:, -1] > 0.95).mean())
print("large: final mean", large[:, -1].mean().round(3), "stuck on arm 2:", stuck)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5))
fig.subplots_adjust(wspace=0.3)
etas = np.linspace(0, 40, 400)
Jl = np.array([sm(h0 + e * g) @ r for e in etas])
a1.plot(etas, J0 + etas * (g @ g), color="#999999", lw=1.2, ls=(0, (4, 2)))
a1.plot(etas, Jl, color=lm.ACCENT, lw=1.9)
a1.axhline(1.0, color=lm.GREEN, lw=0.8, ls=(0, (1, 1.5)))
a1.text(39.5, 1.03, "best possible (always arm 1)", color=lm.GREEN, fontsize=7.5, ha="right")
a1.text(1.5, 1.6, "straight-line\nprediction\n$J + \\eta\\,\\Vert g \\Vert^2$", color="#888888", fontsize=7.5)
lm.annotate(a1, "what actually happens:\nall bets on arm 2, $J \\to 0.8$", xy=(30, 0.80),
            xytext=(12.5, 0.42), color=lm.ACCENT)
a1.set_xlim(0, 40); a1.set_ylim(0.3, 2.0)
a1.set_xlabel("step size $\\alpha$ along the gradient"); a1.set_ylabel("expected reward $J$")
a1.set_title("(a) one exact gradient step", fontsize=8.5, loc="left")

t = np.arange(steps + 1)
for row in large[:40]:
    a2.plot(t, row, color=lm.CORAL, lw=0.5, alpha=0.3)
for row in small[:40]:
    a2.plot(t, row, color=lm.ACCENT, lw=0.5, alpha=0.3)
a2.plot(t, small.mean(0), color=lm.ACCENT, lw=1.8)
a2.plot(t, large.mean(0), color=lm.CORAL, lw=1.8)
best = (small[:, -1] > 0.95).mean()
a2.text(1480, 1.005, f"small steps: {best * 100:.0f} of 100\nruns already on arm 1", color=lm.ACCENT, fontsize=7.5,
        ha="right", va="bottom")
a2.text(1480, 0.74, f"large steps: {stuck * 100:.0f} of 100 runs\nstuck on arm 2 for good",
        color=lm.CORAL, fontsize=7.5, ha="right", va="top")
a2.set_xlim(0, steps); a2.set_ylim(0.5, 1.12)
a2.set_xlabel("pull"); a2.set_ylabel("expected reward of policy")
a2.set_title("(b) sampled gradient steps, 100 runs each", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_stepsize")
