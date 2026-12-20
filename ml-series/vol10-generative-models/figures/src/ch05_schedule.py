"""Chapter 5: noise schedules and loss weights (exact formulas).

ch05_schedule : (a) signal and noise coefficients sqrt(abar_t), sqrt(1-abar_t)
                for the DDPM linear schedule (beta 1e-4 -> 0.02, T = 1000)
                and the cosine schedule (Nichol & Dhariwal 2021, s = 0.008);
                (b) signal-to-noise ratio abar/(1-abar), log scale;
ch05_weights  : margin plot. The weight lambda_t = beta_t / (2 alpha_t (1-abar_t))
                that the true ELBO puts on each step's noise-prediction error
                (sigma_t^2 = beta_t), versus the uniform weight of L_simple;
                both normalised to average 1.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch05_common import np, T, ALPHA, BETA, ABAR, cosine_abar  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
t = np.arange(0, T + 1)
ab_lin = np.concatenate([[1.0], ABAR])
ab_cos = np.clip(cosine_abar(t), 1e-12, 1)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.95))
gs = fig.add_gridspec(1, 2, wspace=0.34)
ax = fig.add_subplot(gs[0, 0])
ax.plot(t, np.sqrt(ab_lin), color=lm.ACCENT, lw=1.7)
ax.plot(t, np.sqrt(1 - ab_lin), color=lm.GRAY, lw=1.7)
ax.plot(t, np.sqrt(ab_cos), color=lm.ACCENT, lw=1.3, ls=(0, (3, 2)))
ax.plot(t, np.sqrt(1 - ab_cos), color=lm.GRAY, lw=1.3, ls=(0, (3, 2)))
ax.set_xlim(0, T); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("step $t$", labelpad=1)
lm.annotate(ax, "signal", xy=(470, 0.33), xytext=(420, 0.05), color=lm.ACCENT)
lm.annotate(ax, "noise", xy=(70, 0.23), xytext=(120, 0.05), color=lm.GRAY)
ax.text(990, 0.66, "solid: linear\ndashed: cosine", fontsize=7, color=lm.INK, ha="right", va="center")
ax.set_title("(a) how much signal survives", fontsize=8.5, pad=3)

ax = fig.add_subplot(gs[0, 1])
snr_l = ab_lin[1:] / (1 - ab_lin[1:]); snr_c = ab_cos[1:] / (1 - ab_cos[1:])
ax.semilogy(t[1:], snr_l, color=lm.ACCENT, lw=1.7)
ax.semilogy(t[1:], snr_c, color=lm.ACCENT, lw=1.3, ls=(0, (3, 2)))
ax.axhline(1, color=lm.GRAY, lw=0.6, ls=":")
ax.set_xlim(0, T); ax.set_ylim(1e-5, 1e5)
ax.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4])
ax.set_xlabel("step $t$", labelpad=1)
ax.text(940, 1.8, "SNR $=1$", fontsize=7, color=lm.GRAY, ha="right")
ax.text(640, 1.2e-4, "linear", fontsize=7, color=lm.INK)
ax.text(700, 2e-2, "cosine", fontsize=7, color=lm.INK)
ax.set_title("(b) signal-to-noise ratio", fontsize=8.5, pad=3)

lm.save(fig, __file__, "ch05_schedule")

# --------------------------------------------------------------- weights
tt = np.arange(1, T + 1)
lam = BETA / (2 * ALPHA * (1 - ABAR))
lam = lam / lam.mean()
fig, ax = lm.figure("margin", aspect=0.85)
ax.semilogy(tt, lam, color=lm.ACCENT, lw=1.5)
ax.axhline(1, color=lm.GRAY, lw=1.3)
ax.set_xlim(0, T); ax.set_ylim(0.2, 60)
ax.set_xlabel("step $t$", labelpad=1, fontsize=7.5)
ax.set_xticks([0, 500, 1000]); ax.tick_params(labelsize=7)
ax.text(120, 9, "true ELBO", color=lm.ACCENT, fontsize=7.5)
ax.text(450, 1.3, "$L_{\\mathrm{simple}}$", color=lm.GRAY, fontsize=7.5)
print("lam1/mean", lam[0], "min", lam.min())
lm.save(fig, __file__, "ch05_weights")
