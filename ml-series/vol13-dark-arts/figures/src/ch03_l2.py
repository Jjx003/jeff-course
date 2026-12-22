"""Ch 3: an L2 penalty inside Adam versus decoupled weight decay (AdamW).

Figure: ch03_l2. Experiments: ch03_lab.exp_l2, exp_default_norms, and the
default seeds of exp_knobs (cached JSON).
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch03_lab as L  # noqa: E402
import lmstyle as lm  # noqa: E402

org = L.org
lm.setup(accent="9A6B12")
KEY = "b1.fc"

# ---------------------------------------------------------------- L2
R = org.cached("ch03_l2", L.exp_l2)
D = org.cached("ch03_default_norms", L.exp_default_norms)
K = org.cached("ch03_knobs", L.exp_knobs)
base = [r["final_val"] for r in K["runs"] if r["variant"] in ({"seed": 0}, {"seed": 1}, {"seed": 2})]
l2 = [r for r in R["runs"] if r["variant"].get("wd", 0) > 0]
nowd = [r for r in R["runs"] if r["variant"].get("wd", 1) == 0]
fig, axs = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axs[0]
d0 = D["runs"][0]
ax.plot(d0["norm_step"], d0["norms"][KEY], color=lm.ACCENT, lw=1.8)
ax.text(300, d0["norms"][KEY][-1] * 1.45, r"AdamW, $\lambda=0.1$ (solid) and no decay (dashed)",
        color=lm.ACCENT, fontsize=7.5, va="bottom", ha="center")
ax.plot(nowd[0]["norm_step"], nowd[0]["norms"][KEY], color=lm.GRAY, lw=1.2, ls=(0, (3, 2)))
shades = [lm.CORAL, "#EE8A6E", "#F5B9A6"]
for r, c in zip(sorted(l2, key=lambda r: -r["variant"]["wd"]), shades):
    ax.plot(r["norm_step"], r["norms"][KEY], color=c, lw=1.6)
    ax.text(605, r["norms"][KEY][-1], rf"$L_2$, $\lambda={r['variant']['wd']:g}$", color=lm.CORAL, fontsize=7.5, va="center")
ax.set_yscale("log"); ax.set_xlim(0, 600); ax.set_ylim(6e-5, 0.12)
ax.set_xlabel("step"); ax.set_ylabel("RMS of block-2 MLP input matrix")
ax.set_title("(a) the weights", loc="left")
ax = axs[1]
xs = [0.001, 0.01, 0.1]
yl2 = [next(r["final_val"] for r in l2 if r["variant"]["wd"] == x) for x in xs]
ax.plot(xs, yl2, color=lm.CORAL, marker="o", ms=4)
ax.axhspan(min(base), max(base), color=lm.ACCENT, alpha=0.25, lw=0)
ax.text(0.0105, min(base) - 0.012, "AdamW and no decay\n(3 seeds each, overlapping)", color=lm.ACCENT, fontsize=7.5, va="top", ha="center"); ax.set_ylim(2.0, 2.62)
nv = [r["final_val"] for r in nowd]
ax.axhspan(min(nv), max(nv), color=lm.GRAY, alpha=0.25, lw=0)
ax.set_xscale("log"); ax.set_xlabel(r"$L_2$ strength $\lambda$")
ax.set_ylabel("final validation loss")
ax.set_title("(b) the loss", loc="left")
fig.tight_layout(w_pad=1.5)
print("L2 final:", dict(zip(xs, [round(v, 4) for v in yl2])), "AdamW seeds", [round(v, 4) for v in base],
      "no-decay seeds", [round(v, 4) for v in nv])
for r in l2:
    print("L2", r["variant"], "end norms", {k: round(v[-1], 4) for k, v in r["norms"].items() if k in ("b1.fc", "wte", "head", "b0.qkv")})
print("default end norms", {k: round(v[-1], 4) for k, v in d0["norms"].items()})
print("nowd end norms", {k: round(v[-1], 4) for k, v in nowd[0]["norms"].items()})
lm.save(fig, __file__, "ch03_l2")
