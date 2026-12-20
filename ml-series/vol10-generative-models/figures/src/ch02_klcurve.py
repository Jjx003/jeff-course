"""Chapter 2: the KL penalty of one latent coordinate (margin Figure ch02_klcurve).

KL( N(mu, sigma^2) || N(0, 1) ) = (mu^2 + sigma^2 - 1 - log sigma^2) / 2,
plotted against sigma for mu = 0, 1, 2.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
s = np.linspace(0.05, 2.6, 400)
fig, ax = lm.figure("margin", aspect=0.95)
for mu, col in [(0, lm.ACCENT), (1, lm.BLUE), (2, lm.PURPLE)]:
    kl = 0.5 * (mu ** 2 + s ** 2 - 1 - np.log(s ** 2))
    ax.plot(s, kl, color=col, lw=1.4)
    ax.text(2.62, 0.5 * (mu ** 2 + 2.6 ** 2 - 1 - np.log(2.6 ** 2)), f"$\\mu={mu}$", fontsize=7,
            color=col, va="center")
ax.plot(1, 0, "o", ms=3, color=lm.ACCENT)
ax.set_xlim(0, 3.3); ax.set_ylim(0, 4)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 2, 4])
ax.set_xlabel("$\\sigma$", labelpad=1); ax.set_ylabel("KL (nats)", labelpad=1)
lm.save(fig, __file__, "ch02_klcurve")
