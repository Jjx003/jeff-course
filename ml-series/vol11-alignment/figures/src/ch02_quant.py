"""Ch 2: 4-bit NormalFloat (NF4) quantisation and why it is done block-wise.

NF4 levels are built as in the QLoRA reference implementation: quantiles of
N(0,1) at probabilities evenly spaced from 0.5 to 1 - delta (8 positive, 7
negative, plus an exact zero), delta = (1/32 + 1/30)/2, then divided by the
largest so they span [-1, 1].
ch02_nf4: (a) the 16 NF4 levels against the normal density they were cut
from, with the decision regions (nearest level) alternately shaded, and the
evenly spaced int4 levels (-7..7)/7 for contrast; (b) how often each level is
used when 64-weight blocks of Gaussian weights are absmax-scaled and rounded.
ch02_blockwise: a 4,096-weight tensor of N(0, 0.02^2) weights with three
outliers, scaled by one absmax for the whole tensor vs. one per block of 64.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="2E86C1")

off = 1 - 0.5 * (1 / 32 + 1 / 30)
pos = norm.ppf(np.linspace(off, 0.5, 9)[:-1])
neg = -norm.ppf(np.linspace(off, 0.5, 8)[:-1])
raw = np.sort(np.concatenate([pos, [0.0], neg]))
c = raw.max()
NF4 = raw / c
INT4 = np.arange(-7, 8) / 7
print("NF4", NF4.round(4), "scale", c)


def quantise(w, code, bs):
    wb = w.reshape(-1, bs)
    a = np.abs(wb).max(1, keepdims=True)
    idx = np.abs(wb[..., None] / a[..., None] - code).argmin(-1)
    return (code[idx] * a).ravel(), idx.ravel(), (wb / a).ravel()


# ---------------- figure 1: NF4 levels ----------------
fig, (a1, a2) = lm.figure("text", aspect=0.72, nrows=2,
                          gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.85))
u = np.linspace(-1.08, 1.08, 600)
dens = norm.pdf(u * c) * c                     # density of w/c when w ~ N(0,1)
edges = np.concatenate([[-1.08], (NF4[1:] + NF4[:-1]) / 2, [1.08]])
for i in range(16):
    m = (u >= edges[i]) & (u <= edges[i + 1])
    a1.fill_between(u[m], 0, dens[m], color=lm.ACCENT, alpha=0.22 if i % 2 == 0 else 0.08, lw=0)
a1.plot(u, dens, color=lm.ACCENT, lw=1.2)
for q in NF4:
    a1.plot([q, q], [0, norm.pdf(q * c) * c], color=lm.ACCENT, lw=0.9)
a1.plot(NF4, np.zeros_like(NF4), "o", color=lm.ACCENT, ms=3.2, clip_on=False, zorder=5)
yint = -0.13
a1.plot(INT4, np.full_like(INT4, yint), "s", color=lm.CORAL, ms=2.6, clip_on=False)
a1.axhline(yint, color=lm.CORAL, lw=0.4, xmin=0.02, xmax=0.98)
a1.text(1.12, 0.0, "NF4", color=lm.ACCENT, fontsize=7.5, va="center")
a1.text(1.12, yint, "int4", color=lm.CORAL, fontsize=7.5, va="center")
a1.set_xlim(-1.1, 1.1)
a1.set_ylim(yint - 0.05, 0.85)
a1.set_yticks([])
a1.spines["left"].set_visible(False)
a1.set_xticks([-1, -0.5, 0, 0.5, 1])
a1.set_xticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
a1.tick_params(axis="x", pad=12)
a1.set_xlabel("weight divided by the block's absmax", fontsize=8)
a1.set_title("(a) NF4 levels crowd where weights are common", loc="left", fontsize=8.5)
lm.annotate(a1, "fine spacing\nnear zero", xy=(0.04, 0.55), xytext=(0.42, 0.66), color=lm.INK)
lm.annotate(a1, "coarse spacing\nin the tails", xy=(-0.86, 0.04), xytext=(-1.05, 0.42), color=lm.INK)

rng = np.random.default_rng(0)
w = rng.standard_normal(64 * 20000)
_, i_nf, _ = quantise(w, NF4, 64)
_, i_in, _ = quantise(w, INT4, 64)
f_nf = np.bincount(i_nf, minlength=16) / i_nf.size
f_in = np.bincount(i_in, minlength=15) / i_in.size
H = lambda f: -(f[f > 0] * np.log2(f[f > 0])).sum()
mse_nf = np.mean((w - quantise(w, NF4, 64)[0]) ** 2)
mse_in = np.mean((w - quantise(w, INT4, 64)[0]) ** 2)
print("usage entropy NF4 %.3f int4 %.3f; mse NF4 %.5f int4 %.5f ratio %.3f" % (H(f_nf), H(f_in), mse_nf, mse_in, mse_nf / mse_in))
a2.bar(NF4, f_nf, width=0.035, color=lm.ACCENT, label="NF4")
a2.bar(INT4, f_in, width=0.035, color=lm.CORAL, alpha=0.85, label="int4")
a2.set_xlim(-1.1, 1.1)
a2.set_xticks([-1, -0.5, 0, 0.5, 1])
a2.set_xticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
a2.set_ylabel("fraction of weights", fontsize=8)
a2.set_xlabel("level", fontsize=8)
a2.set_title("(b) how often each level is used (Gaussian weights, blocks of 64)", loc="left", fontsize=8.5)
a2.text(-1.05, 0.205, f"NF4: {H(f_nf):.2f} bits of 4 used;\nsquared error {1-mse_nf/mse_in:.0%} below int4's",
        color=lm.ACCENT, fontsize=7, va="top", linespacing=1.3)
a2.text(0.45, 0.205, f"int4: {H(f_in):.2f} bits used", color=lm.CORAL, fontsize=7, va="top")
a2.set_ylim(0, 0.21)
a2.set_yticks([0, 0.05, 0.1, 0.15])
lm.save(fig, __file__, "ch02_nf4")

# ---------------- figure 2: block-wise scaling ----------------
rng = np.random.default_rng(3)
w = rng.standard_normal(4096) * 0.02
w[[100, 2000, 3500]] = [0.45, -0.6, 0.5]
fig, axes = lm.figure("text", aspect=0.42, ncols=2, sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, bs, title in [(axes[0], 4096, "(a) one scale for the whole tensor"),
                      (axes[1], 64, "(b) one scale per block of 64")]:
    wq, idx, wn = quantise(w, NF4, bs)
    mse = np.mean((w - wq) ** 2)
    zero = np.mean(NF4[idx] == 0)
    used = len(np.unique(idx))
    print(title, "mse", mse, "zero frac", zero, "levels used", used)
    for q in NF4:
        ax.axvline(q, color=lm.GRAY, lw=0.45, zorder=0)
    ax.hist(wn, bins=np.linspace(-1, 1, 161), color=lm.ACCENT, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["\u22121", "0", "1"])
    ax.set_xlabel("weight / absmax", fontsize=8)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.text(-1.0, 3e3 if bs == 4096 else 3e3,
            f"{zero:.0%} of weights round to 0\n{used} of 16 levels used\nmean sq. error {mse:.1e}".replace("e-0", "e\u2212"),
            fontsize=7, va="top", linespacing=1.3,
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
axes[0].set_ylabel("number of weights", fontsize=8)
axes[0].set_ylim(0.7, 8e3)
axes[0].annotate("three outliers\nset the scale", xy=(0.8, 1.3), xytext=(0.22, 40), color=lm.CORAL, fontsize=7.5,
                 bbox=dict(fc="white", ec="none", pad=0.6),
                 arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2, shrinkB=3,
                                 connectionstyle="arc3,rad=-0.2"))
lm.save(fig, __file__, "ch02_blockwise")
