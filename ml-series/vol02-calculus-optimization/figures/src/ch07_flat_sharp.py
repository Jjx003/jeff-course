"""A toy landscape with a sharp deep minimum and a wide shallow one: noise prefers the wide one."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, ptitle, C_GD, C_SGD

A1, c1, s1 = 0.6, -1.5, 0.12
A2, c2, s2 = 0.5, 1.3, 0.8
def f(t): return 0.05*t**2 - A1*np.exp(-(t-c1)**2/(2*s1**2)) - A2*np.exp(-(t-c2)**2/(2*s2**2))
def df(t): return 0.1*t + A1*(t-c1)/s1**2*np.exp(-(t-c1)**2/(2*s1**2)) + A2*(t-c2)/s2**2*np.exp(-(t-c2)**2/(2*s2**2))

ETA, SIG, K, R = 0.044, 2.0, 4000, 4000
SPLIT = -1.13                       # the hilltop between the basins
rng = np.random.default_rng(5)
x0 = rng.uniform(-3.5, 3.5, R)
def run(sig, x, record=None):
    x = x.copy(); hist = [x[record].copy()] if record is not None else None
    for k in range(K):
        x = x - ETA*(df(x) + sig*rng.standard_normal(x.shape))
        if record is not None: hist.append(x[record].copy())
    for k in range(500):            # a final noise-free settle, so endpoints sit at minima
        x = x - ETA*df(x)
    return x, (np.array(hist) if hist is not None else None)
x_gd, _ = run(0.0, x0)
x_sgd, _ = run(SIG, x0)
fs_gd, fs_sgd = np.mean(x_gd < SPLIT), np.mean(x_sgd < SPLIT)
print("sharp fraction GD", fs_gd, "SGD", fs_sgd)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.3))
t = np.linspace(-3.5, 3.5, 1500)
ax = fig.add_axes([0.06, 0.40, 0.42, 0.50])
ax.plot(t, f(t), color=lm.ACCENT, lw=1.6)
ax.axvline(SPLIT, color="#CCCCCC", lw=0.6, ls=(0, (2, 2)), zorder=0)
lm.annotate(ax, "sharp, deeper\n(curvature $\\approx 42$)", (c1 + 0.06, f(c1) - 0.01), (-0.95, -0.74), color=lm.ACCENT)
lm.annotate(ax, "wide and shallower\n(curvature $\\approx 0.84$)", (1.15, f(1.15) + 0.02), (-0.7, 0.3), color=lm.ACCENT)
ax.set_xlim(-3.5, 3.5); ax.set_ylim(-0.78, 0.65)
ax.set_xticklabels([]); ax.set_ylabel("loss", labelpad=1)
ax.set_yticks([-0.4, 0, 0.4])
ptitle(fig, 0.0, 0.99, "(a) the landscape, and where 4000 runs end up")
axb = fig.add_axes([0.06, 0.17, 0.42, 0.2])
for frac, dx, c, lab in [(fs_gd, -0.2, C_GD, "GD"), (fs_sgd, 0.2, C_SGD, "SGD")]:
    for cx, fr in [(c1, frac), (1.15, 1 - frac)]:
        axb.bar(cx + dx, fr, width=0.36, color=c, alpha=0.55 if c == C_GD else 0.9, lw=0)
        axb.text(cx + dx, fr + 0.04, f"{100*fr:.0f}%", color=c, fontsize=7, ha="center")
axb.text(-3.4, 0.75, "GD", color=C_GD, fontsize=7.5)
axb.text(-3.4, 0.25, "SGD", color=C_SGD, fontsize=7.5)
axb.axvline(SPLIT, color="#CCCCCC", lw=0.6, ls=(0, (2, 2)), zorder=0)
axb.set_xlim(-3.5, 3.5); axb.set_ylim(0, 1.25); axb.set_yticks([])
axb.spines["left"].set_visible(False)
axb.set_xlabel("parameter $\\theta$", labelpad=1)

# (c) one run that starts in the sharp basin
ax = fig.add_axes([0.58, 0.17, 0.41, 0.7])
idx = np.where((x0 < SPLIT) & (x0 > -2.0) & (x_sgd > SPLIT))[0][:1]
rng = np.random.default_rng(21)
_, H = run(SIG, x0, record=idx)
ks = np.arange(H.shape[0])
ax.axhspan(-3.5, SPLIT, color=lm.ACCENT, alpha=0.06, lw=0)
ax.plot(ks, H[:, 0], color=C_SGD, lw=0.5)
ax.axhline(c1, color=lm.ACCENT, lw=0.6, ls=(0, (3, 2))); ax.axhline(1.15, color=lm.ACCENT, lw=0.6, ls=(0, (3, 2)))
ax.text(K, c1 - 0.12, "sharp minimum", color=lm.ACCENT, fontsize=7.2, ha="right", va="top")
ax.text(K, 1.15 + 1.05, "wide minimum", color=lm.ACCENT, fontsize=7.2, ha="right", va="bottom")
ax.set_xlim(0, K); ax.set_ylim(-2.6, 3.3)
ax.set_xlabel("step $k$", labelpad=1); ax.set_ylabel("$\\theta_k$", labelpad=1)
ptitle(fig, 0.53, 0.99, "(b) one SGD run, started in the sharp basin")
lm.save(fig, __file__, "ch07_flat_sharp")
print("escape step", np.argmax(H[:, 0] > SPLIT))
