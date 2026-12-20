"""Ch 7: which prompts each method learns from.

A one-parameter view: for a prompt, the policy's chance of a correct answer is
p = sigmoid(z). The expected update to z, per sampled response, is
  REINFORCE with the true mean as baseline:   p(1 - p)
  GRPO, ideal (true mean and std):            sqrt(p(1 - p))
  GRPO with G = 8 (mean, std from the group): E[sqrt(p_hat (1 - p_hat))], p_hat = c/8
  keep one success out of k = 8, then SFT:    (1 - (1 - p)^8)(1 - p) / 8 per response
(a) Each curve divided by its own maximum, so only the shapes are compared.
    The G = 8 curve is checked against a Monte Carlo simulation.
(b) The probability that a group of G samples is not unanimous, i.e. carries
    any signal at all: 1 - p^G - (1 - p)^G.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import binom
import lmstyle as lm

lm.setup(accent="2E86C1")
p = np.linspace(0.0005, 0.9995, 600)
G = 8
c = np.arange(G + 1)
grpo8 = np.array([(binom.pmf(c, G, pp) * np.sqrt(c / G * (1 - c / G))).sum() for pp in p])
# Monte Carlo check of the G = 8 curve: average of sum_i A_i (r_i - p) / G
rng = np.random.default_rng(5)
for pp in (0.1, 0.5, 0.9):
    r = (rng.random((200000, G)) < pp).astype(float)
    sd = r.std(1, keepdims=True)
    A = np.where(sd > 0, (r - r.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
    mc = (A * (r - pp)).mean()
    ex = (binom.pmf(c, G, pp) * np.sqrt(c / G * (1 - c / G))).sum()
    assert abs(mc - ex) < 0.01, (pp, mc, ex)
curves = [
    (p * (1 - p), lm.GRAY, "REINFORCE: $p(1-p)$"),
    (np.sqrt(p * (1 - p)), lm.ACCENT, "GRPO (ideal): $\\sqrt{p(1-p)}$"),
    (grpo8, lm.PURPLE, "GRPO, $G=8$"),
    ((1 - (1 - p) ** 8) * (1 - p), lm.GOLD, "keep one success of 8"),
]
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.28))
for y, col, lab in curves:
    a1.plot(p, y / y.max(), color=col, lw=1.8 if col != lm.PURPLE else 1.3,
            ls="-" if col != lm.PURPLE else (0, (4, 2)))
lm.annotate(a1, "REINFORCE: $p(1-p)$", xy=(0.13, 0.13 * 0.87 / 0.25), xytext=(0.3, 0.16), color="#666666")
a1.text(0.5, 1.035, "GRPO (ideal std)", color=lm.ACCENT, fontsize=7.5, ha="center")
a1.text(0.86, 0.73, "GRPO,\n$G=8$", color=lm.PURPLE, fontsize=7.5)
a1.text(0.16, 1.035, "keep one\nsuccess of 8", color=lm.GOLD, fontsize=7.5, ha="center", va="bottom")
a1.set_xlim(0, 1); a1.set_ylim(0, 1.22)
a1.set_xlabel("$p$: the model's current solve rate on the prompt")
a1.set_ylabel("expected update (scaled to peak 1)")
a1.set_title("(a) how hard each method pushes", loc="left", fontsize=8.5)

for g, col in [(4, lm.GOLD), (8, lm.ACCENT), (16, lm.PURPLE), (64, lm.GREEN)]:
    y = 1 - p ** g - (1 - p) ** g
    a2.plot(p, y, color=col, lw=1.7)
    i = np.argmin(abs(p - 0.04)) if g != 4 else np.argmin(abs(p - 0.2))
a2.text(0.5, 0.78, "$G=4$", color=lm.GOLD, fontsize=7.5, ha="center")
lm.annotate(a2, "$G=16$", xy=(0.06, 1 - 0.94 ** 16), xytext=(0.2, 0.62), color=lm.PURPLE)
lm.annotate(a2, "$G=64$", xy=(0.025, 1 - 0.975 ** 64), xytext=(0.2, 0.86), color=lm.GREEN)
lm.annotate(a2, "$G=8$", xy=(0.06, 1 - 0.94 ** 8), xytext=(0.2, 0.36), color=lm.ACCENT)
a2.set_xlim(0, 1); a2.set_ylim(0, 1.12)
a2.set_xlabel("$p$")
a2.set_ylabel("P(group is not unanimous)")
a2.set_title("(b) groups that carry any signal", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_weights")
