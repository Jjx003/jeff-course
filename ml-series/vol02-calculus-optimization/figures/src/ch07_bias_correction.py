"""Margin figure: a running average started at zero lags; dividing by 1 - beta^k removes the lag."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, C_ADAM

rng = np.random.default_rng(4)
K, beta = 40, 0.9
g = 1.0 + 0.25*rng.standard_normal(K)       # noisy gradients with true mean 1
m = 0.0; raw, cor = [], []
for k in range(1, K + 1):
    m = beta*m + (1 - beta)*g[k-1]
    raw.append(m); cor.append(m/(1 - beta**k))
fig, ax = lm.figure("margin", aspect=0.8)
ks = np.arange(1, K + 1)
ax.plot(ks, g, "o", ms=1.8, color=lm.GRAY, mew=0)
ax.plot(ks, raw, color=lm.CORAL, lw=1.2)
ax.plot(ks, cor, color=C_ADAM, lw=1.2)
ax.axhline(1, color="#CCCCCC", lw=0.5, zorder=0)
ax.text(13, 0.32, "$m_k$ (raw)", color=lm.CORAL, fontsize=7)
ax.text(18, 1.42, "$m_k/(1-\\beta^k)$", color=C_ADAM, fontsize=7)
ax.set_xlim(0, K); ax.set_ylim(0, 1.65)
ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 1])
ax.tick_params(labelsize=6.5)
ax.set_xlabel("step $k$", fontsize=7, labelpad=0)
lm.save(fig, __file__, "ch07_bias_correction")
