"""Chapter 3 helper + figure: exact emulation of small floating-point formats,
and the number line of a toy 7-bit format (ch03_numberline.pdf).

Other ch03 scripts import `quantize` and `FORMATS` from here.

quantize(x, fmt) rounds float64 values to the nearest representable value of
a binary floating-point format with `E` exponent bits and `M` fraction bits
(round to nearest, ties to even; subnormals; overflow to inf or saturation).
It reproduces numpy.float16 bit-for-bit (checked in __main__).
"""
import sys
import pathlib

import numpy as np

# name: (E, M, max finite value, has_inf)
FORMATS = {
    "fp32": (8, 23, (2 - 2.0**-23) * 2.0**127, True),
    "tf32": (8, 10, (2 - 2.0**-10) * 2.0**127, True),
    "fp16": (5, 10, 65504.0, True),
    "bf16": (8, 7, (2 - 2.0**-7) * 2.0**127, True),
    "e5m2": (5, 2, 57344.0, True),
    "e4m3": (4, 3, 448.0, False),   # OCP/NVIDIA "E4M3FN": no inf, max 448
    "e2m1": (2, 1, 6.0, False),     # FP4
    "toy":  (3, 3, 15.0, True),     # 7-bit teaching format (sign + E3 + M3)
}


def params(fmt):
    E, M, vmax, has_inf = FORMATS[fmt] if isinstance(fmt, str) else fmt
    bias = 2 ** (E - 1) - 1
    emin = 1 - bias
    return E, M, vmax, has_inf, emin


def quantize(x, fmt, mode="nearest", rng=None, saturate=False):
    """Round x (array) to format `fmt`. mode: 'nearest' (ties to even) or
    'stochastic'. Overflow -> +-inf if the format has inf (and not
    saturate), else clamp to +-max."""
    E, M, vmax, has_inf, emin = params(fmt)
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.where(ax > 0, ax, 1.0)))
    e = np.maximum(e, emin)                 # subnormal range shares emin's spacing
    q = np.exp2(e - M)                      # spacing (ulp) at x
    if mode == "nearest":
        y = np.round(x / q) * q             # numpy rounds half to even
    else:
        rng = rng or np.random.default_rng(0)
        y = np.floor(x / q + rng.random(x.shape)) * q
    over = np.abs(y) > vmax
    if np.any(over):
        if has_inf and not saturate:
            y = np.where(over, np.sign(y) * np.inf, y)
        else:
            y = np.where(over, np.sign(y) * vmax, y)
    return y


def all_positive(fmt):
    """Every positive finite value of the format, ascending."""
    E, M, vmax, has_inf, emin = params(fmt)
    vals = [k * 2.0 ** (emin - M) for k in range(1, 2 ** M)]      # subnormals
    e = emin
    while True:
        for k in range(2 ** M):
            v = (1 + k / 2 ** M) * 2.0 ** e
            if v > vmax:
                return np.array(vals)
            vals.append(v)
        e += 1


def _check():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.standard_normal(200000) * 10.0 ** rng.uniform(-9, 5, 200000),
                        np.array([65504, 65519.99, 65520, 2.0**-25, 2.0**-25 * 1.01, 2049, 2051])])
    a = quantize(x, "fp16")
    b = x.astype(np.float16).astype(np.float64)
    assert np.array_equal(a, b), np.flatnonzero(a != b)[:10]
    y = rng.standard_normal(100000).astype(np.float32).astype(np.float64)
    assert np.array_equal(quantize(y, "fp32"), y)
    assert len(all_positive("e4m3")) == 126 and all_positive("e4m3")[-1] == 448
    assert all_positive("e5m2")[-1] == 57344
    assert list(all_positive("e2m1")) == [0.5, 1, 1.5, 2, 3, 4, 6]
    print("quantize() matches numpy float16 exactly")


def _figure():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
    import lmstyle as lm
    import matplotlib.pyplot as plt
    lm.setup(accent="424949")

    vals = all_positive("toy")
    E, M, vmax, _, emin = params("toy")
    sub = vals[vals < 2.0 ** emin]
    nor = vals[vals >= 2.0 ** emin]

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 2.75),
                             gridspec_kw=dict(height_ratios=[1, 1], hspace=1.05))
    # (a) linear axis
    ax = axes[0]
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    binade_cols = [lm.BLUE, lm.GREEN, lm.PURPLE, lm.GOLD, lm.CORAL, lm.BLUE]
    gaplab = {0: r"gap $\frac{1}{8}$", 1: r"gap $\frac{1}{4}$", 2: r"gap $\frac{1}{2}$", 3: "gap 1"}
    for e in range(emin, 4):
        lo, hi = 2.0 ** e, 2.0 ** (e + 1)
        c = binade_cols[(e - emin) % len(binade_cols)]
        pts = nor[(nor >= lo) & (nor < hi)]
        ax.vlines(pts, -0.35, 0.35, color=c, lw=1.4 if e >= 0 else 0.9)
        if e >= 0:
            ax.axvspan(lo, min(hi, vmax + 0.5), color=c, alpha=0.08, lw=0)
            ax.text((lo + min(hi, 16)) / 2, 0.6, gaplab[e],
                    ha="center", va="bottom", fontsize=7.5, color=lm.INK)
    ax.vlines(sub, -0.35, 0.35, color=lm.CORAL, lw=0.9)
    ax.vlines([0], -0.35, 0.35, color=lm.INK, lw=1.4)
    ax.annotate("everything below 1:\n23 positive values crammed in here",
                xy=(0.5, -0.4), xytext=(1.6, -1.55), fontsize=7.5, color=lm.INK,
                ha="left", arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7,
                                           connectionstyle="arc3,rad=-0.2"))
    ax.annotate("largest: 15", xy=(15, -0.4), xytext=(12.4, -1.55), fontsize=7.5,
                color=lm.INK, arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7))
    ax.set_xlim(-0.3, 16.3)
    ax.set_ylim(-1.7, 1.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 1, 2, 4, 8, 15])
    ax.set_title("(a) on an ordinary (linear) number line", loc="left", fontsize=8.5)

    # (b) log axis
    ax = axes[1]
    for e in range(emin, 4):
        lo, hi = 2.0 ** e, 2.0 ** (e + 1)
        c = binade_cols[(e - emin) % len(binade_cols)]
        ax.axvspan(lo, min(hi, 16), color=c, alpha=0.08, lw=0)
        pts = nor[(nor >= lo) & (nor < hi)]
        ax.vlines(pts, -0.35, 0.35, color=c, lw=1.2)
    ax.vlines(sub, -0.35, 0.35, color=lm.CORAL, lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xlim(2.0 ** (emin - M) * 0.8, 17)
    ax.set_ylim(-1.0, 1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ticks = [2.0 ** k for k in range(emin - M, 5)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rf"$2^{{{k}}}$" for k in range(emin - M, 5)])
    ax.minorticks_off()
    ax.text(2.0 ** (emin - M + 1.0), 0.55, "subnormals:\nevenly spaced, gap $2^{-5}$",
            fontsize=7.5, color=lm.CORAL, ha="center", va="bottom")
    ax.text(2.0 ** 0.6, 0.55, "normal numbers: 8 per power of two",
            fontsize=7.5, color=lm.INK, ha="center", va="bottom")
    ax.set_title("(b) on a logarithmic number line", loc="left", fontsize=8.5)
    lm.save(fig, __file__, "ch03_numberline")


if __name__ == "__main__":
    _check()
    _figure()
