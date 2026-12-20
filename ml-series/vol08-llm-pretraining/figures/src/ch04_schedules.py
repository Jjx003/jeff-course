"""Chapter 4: learning-rate schedules and warmup.
  ch04_schedules  the schedule zoo (shapes only; LR as a fraction of peak).
  ch04_warmup     (a) Adam's very first step on the toy model (ch04_toylib):
                  |update| / lr for every parameter, versus plain SGD's;
                  (b) the first 300 steps at a high learning rate (2^-5), with
                  and without a 100-step linear warmup (3 seeds each).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch04_toylib as toy

lm.setup(accent="4A235A")
A = lm.ACCENT

# ------------------------------------------------------------ schedule zoo
T = 1000
t = np.arange(1, T + 1)
w = 40
def warm(t): return np.minimum(1.0, t / w)
inv = np.minimum(t ** -0.5, t * w ** -1.5) * np.sqrt(w)
cos10 = warm(t) * np.where(t < w, 1, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - w) / (T - w))))
lin0 = warm(t) * np.where(t < w, 1, 1 - (t - w) / (T - w))
cd = int(0.8 * T)
wsd = warm(t) * np.where(t < cd, 1, 1 - (t - cd) / (T - cd))
fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.45), sharey=True,
                         gridspec_kw=dict(wspace=0.12))
for ax, y, title, col in [(axes[0], inv, "(a) inverse square root", lm.GRAY),
                          (axes[1], cos10, "(b) cosine to 10%", A),
                          (axes[2], lin0, "(c) linear to zero", lm.BLUE),
                          (axes[3], wsd, "(d) warmup-stable-decay", lm.GREEN)]:
    ax.fill_between(t / T, 0, y, color=col, alpha=0.12, lw=0)
    ax.plot(t / T, y, color=col, lw=1.6)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "", "end"])
    ax.set_ylim(0, 1.12); ax.set_xlim(0, 1)
axes[0].set_yticks([0, 0.5, 1]); axes[0].set_yticklabels(["0", "", "peak"])
axes[0].set_ylabel("learning rate", labelpad=1)
lm.annotate(axes[0], "warmup", xy=(0.03, 0.6), xytext=(0.25, 0.75), color=lm.INK)
lm.annotate(axes[3], "cooldown", xy=(0.9, 0.5), xytext=(0.3, 0.3), color=lm.INK)
lm.save(fig, __file__, "ch04_schedules")

# ------------------------------------------------------------ Adam's first step
rng = np.random.default_rng(0)
P, mult = toy.init(256, rng, "sp")
X, Y = toy.batch(rng, 128)
_, G, _ = toy.loss_grad(P, X, Y)
g = np.concatenate([v.ravel() for v in G.values()])
lr = 1e-3
adam = np.abs(lr * g / (np.abs(g) + 1e-8)) / lr          # step 1 of bias-corrected Adam
sgd = np.abs(lr * g) / lr
nz = g != 0
print("params", g.size, "nonzero grads", nz.mean(), "adam |u|/lr range", adam[nz].min(), adam[nz].max())
print("sgd |g| percentiles", np.percentile(sgd[nz], [1, 50, 99]))

# ------------------------------------------------------------ warmup runs
HI = 2.0 ** -5
runs = {}
for wu in (0, 100):
    runs[wu] = np.array([toy.train(256, HI, 300, warmup=wu, seed=s)["train"] for s in range(3)])
    print("warmup", wu, "loss at steps 1,2,3,5,10,50,100,300:",
          np.round(runs[wu].mean(0)[[0, 1, 2, 4, 9, 49, 99, 299]], 2))

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3),
                              gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.28))
bins = np.arange(-14, 1.01, 0.25)
ax.hist(np.log10(sgd[nz]), bins=bins, color=lm.GRAY, alpha=0.75, weights=np.full(nz.sum(), 1 / nz.sum()))
ax.bar([0.0], [1.0], width=0.25, color=A)
ax.text(-0.25, 0.93, "Adam:\nevery\nparameter\nmoves by\n(almost) $\\eta$", color=A, fontsize=7.5,
        ha="right", va="top")
ax.text(-9.3, 0.25, "SGD: step sizes\nspread over\nmany decades", color=lm.GRAY, fontsize=7.5,
        ha="center")
ax.set_xlim(-14, 1)
ax.set_xticks([-12, -8, -4, 0]); ax.set_xticklabels([r"$10^{-12}$", r"$10^{-8}$", r"$10^{-4}$", "1"])
ax.set_xlabel(r"$|\Delta\theta_i| \,/\, \eta$ on step 1", labelpad=1)
ax.set_ylabel("fraction of parameters", labelpad=1)
ax.set_ylim(0, 1.05)
ax.set_title("(a) the first step", fontsize=8.5, loc="left")

steps = np.arange(1, 301)
def smooth(y, k=9):
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")
for wu, col, lab in [(0, lm.CORAL, "no warmup"), (100, A, "100-step warmup")]:
    for r in runs[wu]:
        ax2.plot(steps, r, color=col, lw=0.4, alpha=0.3)
    m = runs[wu].mean(0)
    ax2.plot(steps, np.concatenate([m[:10], smooth(m)[10:]]), color=col, lw=1.7)
lm.annotate(ax2, "no warmup: the first\nsteps wreck the random\ninitialisation", xy=(2.1, 8.0),
            xytext=(4.2, 6.6), color=lm.CORAL)
ax2.text(1.15, 3.4, "with warmup", color=A, fontsize=7.5)
ax2.text(110, 6.0, "warmup\nends", color=A, fontsize=7, ha="left")
ax2.axvline(100, color=A, lw=0.6, ls=":")
ax2.set_xscale("log")
ax2.set_xlim(1, 300); ax2.set_ylim(2.0, 9.0)
ax2.set_xticks([1, 3, 10, 30, 100, 300]); ax2.set_xticklabels(["1", "3", "10", "30", "100", "300"])
ax2.set_xlabel("step (log scale)", labelpad=1); ax2.set_ylabel("training loss", labelpad=1)
ax2.set_title(r"(b) the first 300 steps at a high rate, $\eta=2^{-5}$", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_warmup")
