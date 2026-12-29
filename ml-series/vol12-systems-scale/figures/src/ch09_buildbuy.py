"""Chapter 9: renting GPUs versus paying per token.

Illustrative prices only. A replica (one A100 80 GB, 7B model, bf16) is
assumed to sustain X = 1,550 output tokens/s when fully busy, the idealised
full-memory figure of Chapter 7. (a) Cost per million tokens of a rented
GPU at $2 and $4 per hour versus its average utilisation u, against flat
per-token API prices. (b) Monthly bill against monthly volume: API at
$1 per million versus self-hosting at $2/GPU-hour, average utilisation
50%, at least two replicas, plus a fixed $20k/month of engineering time.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
X = 1550.0
HOURS = 730.0


def per_m(h, u):
    return h / (3600 * X * u) * 1e6


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                               gridspec_kw=dict(wspace=0.34))
u = np.linspace(0.08, 1.0, 300)
for h, col, yl in [(2.0, lm.ACCENT, 0.0), (4.0, lm.PURPLE, 0.0)]:
    ax1.plot(u, per_m(h, u), color=col)
lm.annotate(ax1, "rent at \\$2/h", xy=(0.22, per_m(2.0, 0.22)), xytext=(0.03, 0.72), color=lm.ACCENT)
ax1.text(0.36, 2.3, "rent at \\$4/h", color=lm.PURPLE, fontsize=8, ha="left")
for p, ls in [(0.25, ":"), (0.5, "--"), (1.0, "-.")]:
    ax1.axhline(p, color=lm.CORAL, lw=1.0, ls=ls)
    plab = f"{p:g}" if p == 1.0 else f"{p:.2f}"
    ax1.text(1.0, p + (0.04 if p > 0.3 else -0.04), f"API \\${plab}/M", color=lm.CORAL, fontsize=7.5,
             ha="right", va="bottom" if p > 0.3 else "top")
us = per_m(2.0, 1.0) / 0.5
ax1.plot([us], [0.5], "o", color=lm.INK, ms=3.5)
lm.annotate(ax1, f"break-even\n$u^*={us:.2f}$", xy=(us, 0.5), xytext=(0.80, 1.55))
ax1.set_ylim(0, 3.0)
ax1.set_xlim(0, 1.02)
ax1.set_xlabel("average utilisation $u$ of the rented GPU")
ax1.set_ylabel("\\$ per million output tokens")
ax1.set_title("(a) per-token cost of a rented GPU", loc="left", fontsize=8.5)

V = np.logspace(8, 11.5, 600)  # tokens per month
p_api = 1.0
api = V * p_api / 1e6
cap = X * 3600 * HOURS * 0.5  # tokens per GPU-month at u = 0.5
G = np.maximum(2, np.ceil(V / cap))
own = G * 2.0 * HOURS + 20000
ax2.plot(V / 1e9, api / 1e3, color=lm.CORAL)
ax2.plot(V / 1e9, own / 1e3, color=lm.ACCENT, drawstyle="steps-post")
# crossing
idx = np.argmax(own < api)
vx = V[idx] / 1e9
ax2.axvline(vx, color=lm.GRAY, lw=0.7, ls=(0, (2, 2)))
ax2.text(vx * 1.08, 4.0, f"cross-over\n$\\approx${vx:.0f}B tokens/month", fontsize=7.5, color=lm.INK)
ax2.text(0.3, 0.11, "API, \\$1/M", color=lm.CORAL, fontsize=8)
ax2.text(0.13, 32, "self-host: 2+ GPUs\n+ \\$20k/month of people", color=lm.ACCENT, fontsize=8)
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(0.1, 300)
ax2.set_ylim(0.08, 400)
ax2.set_xlabel("volume (billion tokens per month)")
ax2.set_ylabel("monthly bill (\\$ thousand)")
ax2.set_title("(b) the bill, at 50% utilisation", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_buildbuy")
print("u* for p=0.5:", us, "per_m(2,1)", per_m(2, 1), "crossover B tokens", vx, "GPUs there", G[idx])
