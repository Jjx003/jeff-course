"""Chapter 8: a model trained on its own samples drifts and narrows (Figure ch08_collapse).

Generation 0 is N(0, 1). At every generation we draw M = 20 samples from the
current model, fit a Gaussian by maximum likelihood (sample mean, variance
with 1/M), and make that fit the next generation's model.
(a) sigma over 150 generations for 40 independent runs (faint), their
    median (bold), and sqrt(E[sigma_t^2]) = ((M-1)/M)^(t/2) (dashed).
(b) mean +- 2 sd over the first 60 generations for two of the runs.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
M, G, RUNS = 20, 150, 40
rng = np.random.default_rng(5)
mus = np.zeros((RUNS, G + 1)); sig = np.ones((RUNS, G + 1))
for r in range(RUNS):
    for t in range(G):
        x = rng.normal(mus[r, t], sig[r, t], M)
        mus[r, t + 1], sig[r, t + 1] = x.mean(), x.std()      # np.std uses 1/M: the MLE
med = np.median(sig, 0)
theory = ((M - 1) / M) ** (np.arange(G + 1) / 2)
print("median sigma at t=10,50,150:", np.round(med[[10, 50, 150]], 5))
print("sqrt(E sigma^2) at t=10,50,150:", np.round(theory[[10, 50, 150]], 5))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), gridspec_kw=dict(wspace=0.32, width_ratios=[1.25, 1]))
ax = axs[0]
t = np.arange(G + 1)
for r in range(RUNS):
    ax.semilogy(t, sig[r], color=lm.ACCENT, lw=0.5, alpha=0.22)
ax.semilogy(t, med, color=lm.ACCENT, lw=1.8)
ax.semilogy(t, theory, color=lm.INK, lw=1.0, ls="--")
ax.set_xlim(0, G); ax.set_ylim(1e-5, 3)
ax.set_xlabel("generation", fontsize=8); ax.set_ylabel(r"fitted $\sigma$", fontsize=8)
ax.text(95, 0.2, r"$\sqrt{\mathbb{E}[\sigma_t^2]}$", fontsize=7.5, color=lm.INK)
ax.text(60, 1.5e-4, "median run", fontsize=7.5, color=lm.ACCENT)
ax.set_title("(a) forty runs, twenty samples each", fontsize=8, loc="left", pad=3)
ax = axs[1]
for r, col in zip([int(np.argsort(sig[:, 60])[RUNS // 2]), int(np.argsort(mus[:, -1])[RUNS - 3])], [lm.ACCENT, lm.BLUE]):
    ax.fill_between(t, mus[r] - 2 * sig[r], mus[r] + 2 * sig[r], color=col, alpha=0.18, lw=0)
    ax.plot(t, mus[r], color=col, lw=1.1)
ax.axhline(2, color="#999999", lw=0.7, ls="--"); ax.axhline(-2, color="#999999", lw=0.7, ls="--")
ax.text(60, 2.12, "original $\\pm 2\\sigma$", fontsize=7, color="#777777", ha="right", va="bottom")
ax.set_xlim(0, 60); ax.set_ylim(-2.9, 2.9)
ax.set_xlabel("generation", fontsize=8); ax.set_ylabel(r"$\mu_t \pm 2\sigma_t$", fontsize=8)
ax.set_title("(b) two runs: drift and shrink", fontsize=8, loc="left", pad=3)
lm.save(fig, __file__, "ch08_collapse")
