"""Chapter 5: overriding a prior with flipped labels.
Two concepts for a sentiment prompt: 'sentiment' (positive review -> positive)
with prior 1 - 1e-4, and 'flipped' (positive review -> negative) with prior 1e-4.
A model that reads the review correctly with probability 1 - eps assigns a
flipped label probability eps under 'sentiment' and 1 - eps under 'flipped'.
After k flipped demonstrations, log posterior odds = log prior odds + k log((1-eps)/eps).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
p0 = 1e-4
lo0 = np.log(p0 / (1 - p0))
ks = np.arange(0, 41)
cases = [(0.05, A, "sharp reader\n$\\varepsilon=0.05$"),
         (0.2, lm.CORAL, "$\\varepsilon=0.2$"),
         (0.35, lm.GOLD, "blurry reader\n$\\varepsilon=0.35$")]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                              gridspec_kw=dict(wspace=0.42))
for eps, col, lab in cases:
    lo = lo0 + ks * np.log((1 - eps) / eps)
    ax.plot(ks, lo, color=col, lw=1.6, marker="o", ms=2.0)
    post = 1 / (1 + np.exp(-lo))
    ax2.plot(ks, post, color=col, lw=1.6, marker="o", ms=2.0)
    kstar = -lo0 / np.log((1 - eps) / eps)
    print(eps, "slope", np.log((1 - eps) / eps), "crossing k", kstar)
ax.axhline(0, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(39.5, 0.7, "even odds", color=lm.GRAY, fontsize=7, ha="right")
ax.set_xlim(0, 40); ax.set_ylim(-11, 16)
ax.set_xlabel("flipped examples in the prompt, $k$", labelpad=1)
ax.set_ylabel("log posterior odds (nats)", labelpad=1)
ax.set_title("(a) evidence adds up", fontsize=8.5, loc="left")
for j, (eps, col, lab) in enumerate(cases):
    c2 = col if col != lm.GOLD else "#9C7414"
    extra = ["  sharp reader", "", "  blurry reader"][j]
    ax.text(39.5, -2.6 - 2.5 * j, f"$\\varepsilon={eps:g}${extra}", color=c2, fontsize=7.2, ha="right", va="center")
lm.annotate(ax, "prior odds $10^{-4}$", xy=(0.3, lo0), xytext=(12, -10.3))
ax2.set_xlim(0, 40); ax2.set_ylim(-0.03, 1.05)
ax2.set_xlabel("flipped examples in the prompt, $k$", labelpad=1)
ax2.set_ylabel("$P(\\mathrm{flipped}\\mid\\mathrm{prompt})$", labelpad=1)
ax2.set_title("(b) belief in the flipped task", fontsize=8.5, loc="left")
for eps, col, lab in cases:
    sl = np.log((1 - eps) / eps)
    kc = int(np.ceil(-lo0 / sl))
    pc = 1 / (1 + np.exp(-(lo0 + kc * sl)))
    c2 = col if col != lm.GOLD else "#9C7414"
    ax2.plot([kc], [pc], "o", ms=5, mfc="white", mec=c2, mew=1.2, zorder=6)
ax2.axhline(0.5, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
lm.save(fig, __file__, "ch05_flip")
