"""Chapter 6, Section 2 (margin): why the maximum is subtracted, as an experiment.

One row of 64 attention scores: 63 seeded N(0, 1) scores plus one top score x,
swept from 0 to 20, with seeded scalar values. The softmax-weighted average of
the values is computed entirely in float16 (every exponential, every running
sum, the final division), two ways:
  naive  : sum_j e^{s_j} v_j / sum_j e^{s_j}
  shifted: the same with s_j replaced by s_j - max_j s_j
and compared with a float64 reference. The naive version is fine until
e^x passes fp16's largest value, 65504 (x > ln 65504 = 11.09), and then
returns NaN (inf / inf). The shifted version stays at fp16 rounding level.
"""
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

warnings.filterwarnings("ignore")
lm.setup(accent="424949")
rng = np.random.default_rng(3)
base = rng.normal(0.0, 1.0, 63)
v = rng.normal(0.0, 1.0, 64)
f16 = np.float16


def avg16(s, shift):
    s = s.astype(f16)
    if shift:
        s = (s - s.max()).astype(f16)
    num, den = f16(0), f16(0)
    for sj, vj in zip(s, v.astype(f16)):   # accumulate in fp16, one term at a time
        e = np.exp(sj).astype(f16)
        num = f16(num + e * vj)
        den = f16(den + e)
    return float(f16(num / den))


xs = np.linspace(0, 20, 81)
err = {True: [], False: []}
for x in xs:
    s = np.append(base, x)
    p = np.exp(s - s.max()); ref = (p @ v) / p.sum()
    for sh in (True, False):
        o = avg16(s, sh)
        err[sh].append(abs(o - ref) / abs(ref) if np.isfinite(o) else np.nan)
err = {k: np.array(e) for k, e in err.items()}

fig, ax = lm.figure("margin", aspect=1.0)
ok = np.isfinite(err[False])
ax.semilogy(xs[ok], err[False][ok], color=lm.CORAL, lw=1.6, alpha=0.8)
ax.semilogy(xs, err[True], color=lm.BLUE, lw=0.9)
x_nan = xs[~ok].min()
ax.axvspan(np.log(65504.0), 20, color=lm.CORAL, alpha=0.10, lw=0)
ax.text(15.6, 3e-2, "naive\n= NaN", color=lm.CORAL, fontsize=7.2, ha="center", va="center")
ax.text(15.6, 1.2e-5, "max\nsubtracted", color=lm.BLUE, fontsize=7.2, ha="center", va="center")
ax.text(5.5, 1.0e-6, "both within\nfp16 rounding", color="#555555", fontsize=7.2, ha="center", va="center")
ax.axvline(np.log(65504.0), color=lm.CORAL, lw=0.6, ls=":")
ax.set_xlim(0, 20); ax.set_ylim(1e-7, 1)
ax.set_xticks([0, 5, 11.09, 20]); ax.set_xticklabels(["0", "5", "11.1", "20"])
ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel("largest score $x$", fontsize=7.5, labelpad=1)
ax.set_ylabel("relative error (fp16)", fontsize=7.5, labelpad=1)
ax.tick_params(labelsize=7)
print("first NaN at x =", x_nan, "max shifted err", np.nanmax(err[True]),
      "naive err before", np.nanmax(err[False][ok]))
lm.save(fig, __file__, "ch06_overflow")
