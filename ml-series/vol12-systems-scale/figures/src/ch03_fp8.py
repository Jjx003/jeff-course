"""Chapter 3: the 8-bit (and 4-bit) formats.

  ch03_fp8lines.pdf  every positive E4M3 / E5M2 value; a tensor before and
                     after per-tensor scaling
  ch03_scaling.pdf   quantisation error vs scale; per-tensor vs per-block
                     scaling with outliers
Synthetic Gaussian tensors (seeded); exact emulation via ch03_formats.
"""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lmstyle as lm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from ch03_formats import quantize, all_positive, params  # noqa: E402

lm.setup(accent="424949")
rng = np.random.default_rng(11)

# ---------------------------------------------------------------- fp8 lines
fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.3),
                         gridspec_kw=dict(height_ratios=[1.0, 1.25], hspace=0.62))
ax = axes[0]
rows = [("e4m3", 1.0, lm.ACCENT), ("e5m2", 0.0, lm.PURPLE)]
for fmt, yb, c in rows:
    vals = all_positive(fmt)
    E, M, vmax, _, emin = params(fmt)
    sub = vals[vals < 2.0 ** emin]
    nor = vals[vals >= 2.0 ** emin]
    ax.vlines(np.log2(nor), yb - 0.28, yb + 0.28, color=c, lw=0.9)
    ax.vlines(np.log2(sub), yb - 0.28, yb + 0.28, color=c, lw=0.9, alpha=0.45)
    ax.text(-25.6, yb, {"e4m3": "E4M3", "e5m2": "E5M2"}[fmt], color=c, fontsize=8.5,
            va="center", ha="left", fontweight="bold")
    ax.text(np.log2(vmax) + 0.5, yb, f"max {vmax:g}", color=c, fontsize=7.5, va="center")
    ax.text(np.log2(vals[0]) - 0.4, yb, f"{len(vals)} values", color=c, fontsize=7.5,
            va="center", ha="right")
# fp16 for comparison
ax.add_patch(plt.Rectangle((-14, -1.15), 14 + np.log2(65504), 0.3, color=lm.GOLD, alpha=0.35, lw=0))
ax.add_patch(plt.Rectangle((-24, -1.15), 10, 0.3, color=lm.GOLD, alpha=0.15, lw=0))
ax.text(-25.6, -1.0, "fp16", color=lm.WARN, fontsize=8.5, va="center", ha="left", fontweight="bold")
ax.text(-1, -1.0, "31,743 values", color=lm.WARN, fontsize=7.5, va="center", ha="center")
ax.set_xlim(-26, 20)
ax.set_ylim(-1.5, 1.5)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks(range(-24, 17, 4))
ax.set_xticklabels([rf"$2^{{{k}}}$" for k in range(-24, 17, 4)])
ax.set_title("(a) every positive value of the two 8-bit formats", loc="left", fontsize=8.5)

ax = axes[1]
sigma = 3e-4
x = rng.standard_normal(200000) * sigma
amax = np.abs(x).max()
s = 2.0 ** np.floor(np.log2(448 / amax))
bins = np.linspace(-26, 10, 145)
for data, c, lab in [(x, lm.CORAL, "raw tensor"), (x * s, lm.ACCENT, r"scaled by $s$")]:
    lv = np.log2(np.abs(data))
    h, _ = np.histogram(lv, bins=bins)
    ax.fill_between(0.5 * (bins[1:] + bins[:-1]), 0, h / h.max(), step="mid", color=c, alpha=0.35, lw=0)
    ax.plot(0.5 * (bins[1:] + bins[:-1]), h / h.max(), drawstyle="steps-mid", color=c, lw=0.8)
lo, hi = np.log2(2.0 ** -9), np.log2(448)
ax.axvspan(lo, hi, color=lm.ACCENT, alpha=0.06, lw=0)
ax.axvline(lo, color=lm.ACCENT, lw=0.7, ls="--")
ax.axvline(hi, color=lm.ACCENT, lw=0.7, ls="--")
ax.text((lo + hi) / 2, 1.12, "what E4M3 can represent", color=lm.ACCENT, fontsize=7.5, ha="center")
raw_zero = np.mean(quantize(x, "e4m3", saturate=True) == 0)
sc_zero = np.mean(quantize(x * s, "e4m3", saturate=True) == 0)
print("raw: frac to zero %.3f; scaled (s=2^%d): %.5f" % (raw_zero, np.log2(s), sc_zero))
ax.text(-17.5, 0.55, f"raw: {100 * raw_zero:.1f}% of\nentries become 0", color=lm.CORAL,
        fontsize=7.5, ha="center")
ax.text(13.8, 0.55, f"scaled: {100 * sc_zero:.3f}%\nbecome 0", color=lm.ACCENT,
        fontsize=7.5, ha="center")
ax.annotate("", xy=(np.log2(amax * s), 0.25), xytext=(np.log2(amax), 0.25),
            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.8))
ax.text((np.log2(amax * s) + np.log2(amax)) / 2, 0.3, rf"$\times s = 2^{{{int(np.log2(s))}}}$",
        fontsize=8, ha="center", va="bottom")
ax.set_xlim(-26, 20)
ax.set_ylim(0, 1.3)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks(range(-24, 17, 4))
ax.set_xticklabels([rf"$2^{{{k}}}$" for k in range(-24, 17, 4)])
ax.set_xlabel("magnitude (log scale)")
ax.set_title(r"(b) a tensor with standard deviation $3\times10^{-4}$, before and after scaling",
             loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_fp8lines")


# ---------------------------------------------------------------- scaling
def relerr(x, q):
    return np.linalg.norm(q - x) / np.linalg.norm(x)


fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.36))
ax = axes[0]
x = rng.standard_normal(100000)
amax = np.abs(x).max()
ks = np.linspace(-14, 14, 113)
for fmt, c, lab in [("e4m3", lm.ACCENT, "E4M3"), ("e5m2", lm.PURPLE, "E5M2")]:
    vmax = params(fmt)[2]
    errs = []
    for k in ks:
        sc = 2.0 ** k * vmax / amax           # k = 0: largest entry lands on the format's max
        errs.append(relerr(x, quantize(x * sc, fmt, saturate=True) / sc))
    errs = np.array(errs)
    ax.plot(ks, errs, color=c, lw=1.4)
    i = np.argmin(np.abs(ks - (-4)))
    print(fmt, "plateau error %.4f" % errs[np.argmin(np.abs(ks - 0))])
    ax.text(-2.5, errs[np.argmin(np.abs(ks + 2.5))] * (0.62 if fmt == "e4m3" else 1.35), lab,
            color=c, fontsize=8.5, ha="center")
ax.set_yscale("log")
ax.set_ylim(0.01, 1.5)
ax.axvline(0, color=lm.GRAY, lw=0.7, ls="--")
ax.set_xlabel(r"$\log_2$ (scaled max $\div$ format max)")
ax.set_ylabel("relative error of the tensor")
ax.text(-13.5, 0.75, "too small:\nvalues sink into\nsubnormals and 0", fontsize=7.5, color=lm.INK, va="top")
ax.text(13.5, 0.75, "too big:\nlarge values\nclip at max", fontsize=7.5, color=lm.INK, va="top", ha="right")
lm.annotate(ax, "biggest entry\nlands on max", xy=(0, 0.02), xytext=(3, 0.013))
ax.set_title("(a) error against the choice of scale", loc="left", fontsize=8.5)


def scaled_quant(x, fmt, block=None):
    """Power-of-two scale per tensor (block=None) or per block of `block`
    consecutive entries, chosen so the block's largest entry fits."""
    E, M, vmax, _, emin = params(fmt)
    emax = int(np.floor(np.log2(vmax)))
    xb = x.reshape(-1, block) if block else x.reshape(1, -1)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    sc = 2.0 ** (np.floor(np.log2(amax)) - emax)    # shared exponent, as in the MX formats
    return (quantize(xb / sc, fmt, saturate=True) * sc).reshape(x.shape)


ax = axes[1]
x = rng.standard_normal(2 ** 16)
idx = rng.choice(x.size, size=x.size // 1000, replace=False)
x[idx] *= 200.0                                     # 0.1% outliers, 200x larger
labels, vals_t, vals_b = [], [], []
for fmt, lab in [("e4m3", "FP8\n(E4M3)"), ("e2m1", "FP4\n(E2M1)")]:
    et = relerr(x, scaled_quant(x, fmt))
    eb = relerr(x, scaled_quant(x, fmt, 32))
    labels.append(lab); vals_t.append(et); vals_b.append(eb)
    # error on the ordinary (non-outlier) entries only
    mask = np.ones(x.size, bool); mask[idx] = False
    print(fmt, "per-tensor %.3f per-block %.3f | normal entries: %.3f vs %.3f" % (
        et, eb, relerr(x[mask], scaled_quant(x, fmt)[mask]), relerr(x[mask], scaled_quant(x, fmt, 32)[mask])))
pos = np.arange(2)
mask = np.ones(x.size, bool); mask[idx] = False
vt = [relerr(x[mask], scaled_quant(x, f)[mask]) for f in ("e4m3", "e2m1")]
vb = [relerr(x[mask], scaled_quant(x, f, 32)[mask]) for f in ("e4m3", "e2m1")]
ax.bar(pos - 0.19, vt, 0.36, color=lm.CORAL, alpha=0.85)
ax.bar(pos + 0.19, vb, 0.36, color=lm.ACCENT, alpha=0.85)
for p_, a, b in zip(pos, vt, vb):
    ax.text(p_ - 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=7.5, color=lm.CORAL)
    ax.text(p_ + 0.19, b + 0.02, f"{b:.2f}", ha="center", fontsize=7.5, color=lm.ACCENT)
ax.set_xticks(pos)
ax.set_xticklabels(labels)
ax.set_ylabel("relative error\n(ordinary entries)")
ax.set_ylim(0, 1.15)
ax.text(-0.42, 1.06, "scale per tensor", color=lm.CORAL, fontsize=7.5, ha="left")
ax.text(-0.42, 0.96, "scale per 32 entries", color=lm.ACCENT, fontsize=7.5, ha="left")
ax.set_title("(b) with 0.1% outliers", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_scaling")
