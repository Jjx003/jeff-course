"""Ch 8, gradient noise in a 10-armed bandit: (1) cosine between a minibatch
policy gradient and the true gradient vs batch size; (2) a constant reward
offset, harmless in expectation, decides which arm 40 seeds lock onto."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")

# ---- (1) cosine vs batch size
d = lab.cached("cosine", lab.exp_cosine)
fig, ax = lm.figure("text", aspect=0.55)
n = np.array(d["n"])
spec = [("loo", lm.ACCENT, "leave-one-out baseline"),
        ("plain", lm.BLUE, "rewards 0/1, no baseline"),
        ("offset3", lm.CORAL, "rewards 3/4, no baseline")]
for key, col, lab_ in spec:
    ax.plot(n, d[key], "o-", color=col, ms=3, lw=1.6)
ax.set_xscale("log", base=2)
ax.set_xticks(n); ax.set_xticklabels([str(v) for v in n])
ax.set_ylim(0, 1); ax.set_xlim(1.6, 1300)
ax.set_xlabel("batch size $n$ (pulls per gradient estimate)")
ax.set_ylabel("cosine with true gradient")
ax.text(70, 0.86, "leave-one-out\nbaseline", color=lm.ACCENT, fontsize=8, ha="right")
ax.text(300, 0.60, "rewards 0/1,\nno baseline", color=lm.BLUE, fontsize=8, ha="left")
ax.text(400, 0.12, "rewards shifted\nby +3", color=lm.CORAL, fontsize=8, ha="left", va="center")
ax.axhline(1, color=lm.GRAY, lw=0.5, ls=":")
lm.save(fig, __file__, "ch08_cosine")

# ---- (2) offsets
o = lab.cached("offset", lab.exp_offset)
names = ["c=-1", "c=0", "c=+1", "c=+3", "leave-one-out"]
titles = ["$c=-1$", "$c=0$", "$c=+1$", "$c=+3$", "baseline"]
fig, axes = lm.plt.subplots(2, 5, figsize=(lm.WIDTHS["wide"], 3.1), sharex="row", sharey="row",
                            gridspec_kw=dict(height_ratios=[1, 1], hspace=0.55, wspace=0.12))
for j, nm in enumerate(names):
    runs = o[nm]
    ax = axes[0, j]
    t = np.arange(len(runs[0]["H"])) * 5
    for r in runs:
        col = lm.ACCENT if r["final_arm"] == 9 else lm.CORAL
        ax.plot(t, r["H"], color=col, lw=0.5, alpha=0.45)
    ax.set_title(titles[j], fontsize=9)
    ax.set_ylim(0, np.log(10) * 1.03)
    if j == 0:
        ax.set_ylabel("policy entropy")
        ax.set_yticks([0, 1, 2])
    ax.set_xticks([0, 200, 400])
    ax.set_xlabel("update", fontsize=8)
    ax = axes[1, j]
    counts = np.bincount([r["final_arm"] for r in runs], minlength=10)
    cols = [lm.CORAL] * 9 + [lm.ACCENT]
    ax.bar(np.arange(1, 11), counts, color=cols, width=0.8)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("arm it ends on", fontsize=8)
    ax.text(0.03, 0.97, f"{counts[9]}/40 best", transform=ax.transAxes, fontsize=7.5,
            va="top", color=lm.ACCENT)
    if j == 0:
        ax.set_ylabel("seeds")
lm.save(fig, __file__, "ch08_offset")
