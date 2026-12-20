"""Ch06: a Gaussian policy learning a continuous action.

One-step task: reward r(a) = 4 exp(-(a-2)^2/2) plus N(0, 0.5^2) noise.
Policy N(mu, sigma^2) with parameters mu and log sigma, started at mu = -1,
sigma = 1. Each iteration draws 8 actions and takes one REINFORCE step with a
running-average baseline (step size 0.02) on both parameters, using
  dlogpi/dmu = (a - mu)/sigma^2,   dlogpi/dlog sigma = (a - mu)^2/sigma^2 - 1.
(a) the policy at several iterations over the reward curve;
(b) mu and sigma during learning (one seeded run, plus 20 more faintly).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

r = lambda a: 4 * np.exp(-(a - 2) ** 2 / 2)


def run(seed, steps=600, alpha=0.02, batch=8):
    rng = np.random.default_rng(seed)
    mu, ls, b, hist = -1.0, 0.0, 0.0, [(-1.0, 1.0)]
    for _ in range(steps):
        s = np.exp(ls)
        a = mu + s * rng.normal(size=batch)
        R = r(a) + 0.5 * rng.normal(size=batch)
        adv = R - b
        b += 0.05 * (R.mean() - b)
        gmu = np.mean(adv * (a - mu) / s ** 2)
        gls = np.mean(adv * (((a - mu) / s) ** 2 - 1))
        mu += alpha * gmu; ls += alpha * gls
        hist.append((mu, np.exp(ls)))
    return np.array(hist)


H = run(0)
others = [run(s) for s in range(1, 21)]
for t in (0, 50, 100, 150, 200, 300, 450, 600):
    print(t, H[t].round(3))
print("sigma peak", H[:, 1].max().round(2), "at", H[:, 1].argmax())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                             gridspec_kw=dict(width_ratios=[1.25, 1]))
fig.subplots_adjust(wspace=0.32)
x = np.linspace(-4.5, 5, 600)
a1.fill_between(x, r(x) / 4 * 2.0, color=lm.GOLD, alpha=0.18, lw=0)
a1.plot(x, r(x) / 4 * 2.0, color=lm.GOLD, lw=1.2)
a1.text(3.35, 1.0, "reward\n(scaled)", color=lm.GOLD, fontsize=7.5)
ts = (0, 60, 120, 170, 250, 450)
shades = [lm.ACCENT + a for a in ("40", "60", "80", "A8", "D0", "FF")]
for t, c in zip(ts, shades):
    mu, s = H[t]
    d = np.exp(-(x - mu) ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)
    a1.plot(x, d, color=c, lw=1.4)
for t, xy, xyt in ((0, (-1.2, 0.40), (-4.3, 1.1)), (120, (0.7, 0.215), (-2.45, 0.6)),
                   (450, (H[450, 0] + 0.12, 2.0), (3.0, 2.3))):
    lm.annotate(a1, f"iteration {t}", xy=xy, xytext=xyt, color=lm.ACCENT)
a1.set_xlim(-4.5, 5); a1.set_ylim(0, 2.75)
a1.set_xlabel("action $a$"); a1.set_ylabel("policy density")
a1.set_title("(a) the policy moves, widens, then narrows", fontsize=8.5, loc="left")

it = np.arange(len(H))
for o in others:
    a2.plot(it, o[:, 0], color=lm.ACCENT, lw=0.5, alpha=0.15)
    a2.plot(it, o[:, 1], color=lm.CORAL, lw=0.5, alpha=0.15)
a2.plot(it, H[:, 0], color=lm.ACCENT, lw=1.6)
a2.plot(it, H[:, 1], color=lm.CORAL, lw=1.6)
a2.axhline(2, color="#AAAAAA", lw=0.6, ls=(0, (2, 2)))
a2.text(590, 2.12, "mean $\\mu$", color=lm.ACCENT, fontsize=8, ha="right", va="bottom")
a2.text(590, 0.32, "spread $\\sigma$", color=lm.CORAL, fontsize=8, ha="right")
a2.set_xlim(0, 600); a2.set_ylim(-1.2, 2.9)
a2.set_xlabel("iteration")
a2.set_title("(b) the two parameters", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_gaussian")
