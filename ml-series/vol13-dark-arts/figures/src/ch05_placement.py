"""Figures: norm placement on a four-block organism.
ch05_placement_lr: final validation loss vs learning rate (pre / post / none).
ch05_placement_depth: stream RMS and stream-gradient RMS at every depth,
at initialisation and after training (learning rate 3e-3)."""
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch05_lib as L  # noqa: E402
import lmstyle as lm  # noqa: E402
import numpy as np  # noqa: E402

res = L.load("placement")
if not res:
    res = L.sweep("placement", L.placement_runs())
lm.setup(accent=L.ACCENT)
COL = {"pre": lm.ACCENT, "post": lm.BLUE, "none": lm.CORAL}
NAME = {"pre": "pre-norm", "post": "post-norm", "none": "no norm"}
LRS = [1e-3, 3e-3, 1e-2, 3e-2]

# ---------------- loss vs learning rate ----------------
fig, ax = lm.figure("text", aspect=0.6)
top = 3.3
for norm in ("pre", "post", "none"):
    xs, ys, div = [], [], []
    for lr in LRS:
        r = res.get(f"{norm}_lr{lr:g}_s0")
        if r is None:
            continue
        if r["diverged"] or not math.isfinite(r["final_val"]) or r["final_val"] > top:
            div.append(lr)
        else:
            xs.append(lr); ys.append(r["final_val"])
    ax.plot(xs, ys, "-o", color=COL[norm], ms=4, lw=1.6)
    for lr in div:
        ax.plot([lr], [top - 0.03], marker="x", color=COL[norm], ms=7, mew=2, clip_on=False)
    # seed spread wherever a second seed exists
    for lr in xs:
        seeds = [res[k]["final_val"] for k in res if k.startswith(f"{norm}_lr{lr:g}_s") and "nowarm" not in k]
        if len(seeds) > 1:
            ax.plot([lr] * 2, [min(seeds), max(seeds)], color=COL[norm], lw=4, alpha=0.35, solid_capstyle="butt")
    if xs and norm == "none":   # its last point sits under pre-norm's seed bar: label the first
        ax.text(xs[0] / 1.15, ys[0], NAME[norm], color=COL[norm], fontsize=8.5, va="center", ha="right")
    elif xs:
        ax.text(xs[-1] * 1.12, ys[-1], NAME[norm], color=COL[norm], fontsize=8.5, va="center")
ax.set_xscale("log")
ax.set_xticks(LRS, [r"$10^{-3}$", r"$3{\times}10^{-3}$", r"$10^{-2}$", r"$3{\times}10^{-2}$"])
ax.minorticks_off()
ax.set_xlim(7e-4, 6e-2)
ax.set_xlabel(r"peak learning rate $\eta$")
ax.set_ylabel("final validation loss (nats/char)")
ax.text(3.3e-2, top - 0.03, "  diverged\n  or $>$%.1f" % top, fontsize=7.5, color=lm.GRAY, va="center")
lm.save(fig, __file__, "ch05_placement_lr")

# ---------------- depth profiles ----------------
fig, axes = lm.figure("wide", aspect=0.38, ncols=2)
fig.subplots_adjust(wspace=0.3)
RUNS = [("pre_lr0.003_s0", "pre", "-", 1.8), ("post_lr0.003_s0", "post", "-", 1.8),
        ("none_lr0.003_s0", "none", "-", 1.8), ("pre_lr0.03_s0", "pre", "--", 1.3),
        ("post_lr0.03_s0", "post", "--", 1.3)]
for key, norm, ls, lw in RUNS:
    r = res.get(key)
    if r is None or "diag_end" not in r:
        continue
    for k, ax in (("stream_rms", axes[0]), ("grad_rms", axes[1])):
        v = r["diag_end"][k]
        ax.plot(range(len(v)), v, ls=ls, color=COL[norm], lw=lw, marker="o", ms=3 if ls == "-" else 2.5,
                mfc=COL[norm] if ls == "-" else "white")
r0 = res.get("pre_lr0.003_s0")
for k, ax in (("stream_rms", axes[0]), ("grad_rms", axes[1])):
    v = r0["diag_init"][k]
    ax.plot(range(len(v)), v, ls=":", color=lm.GRAY, lw=1.2)
for ax in axes:
    ax.set_yscale("log")
    ax.set_xticks(range(5), ["emb", "1", "2", "3", "4"])
    ax.set_xlabel(r"stream after block $\ell$")
    ax.set_xlim(-0.2, 4.75)
axes[0].set_ylabel(r"stream RMS")
axes[1].set_ylabel(r"RMS of $\partial\mathcal{L}/\partial\mathbf{x}^{(\ell)}$")
axes[0].set_title("(a) forward: size of the stream", loc="left")
axes[1].set_title("(b) backward: size of its gradient", loc="left")
# direct labels (positions chosen for the measured curves)
a0, a1 = axes
def lab(ax, x, y, t, c, **kw):
    ax.text(x, y, t, color=c, fontsize=7.5, **kw)
lab(a0, 1.15, 22, r"pre-norm, $3{\times}10^{-2}$", lm.ACCENT)
lab(a0, 4.12, 1.4, "pre", lm.ACCENT, va="center")
lab(a0, 4.12, 0.8, "post", lm.BLUE, va="center")
lab(a0, 4.12, 2.5, "none", lm.CORAL, va="center")
lab(a0, 2.0, 0.045, "initialisation", lm.GRAY)
lab(a1, 1.15, 3e-12, r"post-norm, $3{\times}10^{-2}$", lm.BLUE)
lab(a1, 1.05, 4.5e-8, r"pre-norm, $3{\times}10^{-2}$", lm.ACCENT)
lab(a1, 2.3, 2.2e-4, "initialisation", lm.GRAY)
lm.save(fig, __file__, "ch05_placement_depth")
