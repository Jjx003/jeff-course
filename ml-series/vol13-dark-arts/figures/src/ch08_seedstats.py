"""Ch 8, seeds: final returns of 50 seeds for two configurations (A: no
entropy bonus, B: bonus 0.01) and the chance that an n-seed comparison
gets the ranking wrong, by resampling the 50-seed pools."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")
d = lab.cached("seeds", lab.exp_seeds)
A, B = np.array(d["A"]), np.array(d["B"])


def iqm(x):
    x = np.sort(x)
    n = len(x)
    return x[int(np.floor(n * 0.25)):int(np.ceil(n * 0.75))].mean()


def misrank():
    rng = np.random.default_rng(0)
    ns = [1, 2, 3, 5, 10, 20]
    out = {"n": ns, "mean": [], "median": []}
    for n in ns:
        a = rng.choice(A, size=(20000, n)); b = rng.choice(B, size=(20000, n))
        out["mean"].append(float((a.mean(1) >= b.mean(1)).mean()))
        out["median"].append(float((np.median(a, 1) >= np.median(b, 1)).mean()))
    return out


m = lab.cached("misrank", misrank)

fig, (ax, ax2) = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                                 gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
rng = np.random.default_rng(1)
for i, (x, col, name) in enumerate([(A, lm.CORAL, "A: no bonus"), (B, lm.ACCENT, "B: entropy bonus")]):
    jit = rng.uniform(-0.17, 0.17, len(x))
    ax.scatter(i + jit, x, s=9, color=col, alpha=0.7, lw=0)
    for val, mk, lab_ in [(x.mean(), "-", "mean"), (np.median(x), "--", "median"), (iqm(x), ":", "IQM")]:
        ax.plot([i - 0.3, i + 0.3], [val, val], color=lm.INK, lw=1.1, ls=mk)
        if i == 0:
            ax.text(i - 0.34, val, lab_, fontsize=7, va="center", ha="right")
    ax.text(i, 1.08, name, ha="center", fontsize=8, color=col)
    ax.text(i, -0.04, f"{(x > 0.6).mean():.0%} find\nthe treasure", ha="center", va="top", fontsize=7, color=col)
ax.set_xlim(-0.95, 1.45); ax.set_ylim(-0.25, 1.12)
ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
ax.set_ylabel("final return (50 seeds each)")
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

ns = np.array(m["n"])
ax2.plot(ns, m["mean"], "o-", color=lm.ACCENT, ms=3.5, label="compare means")
ax2.plot(ns, m["median"], "s--", color=lm.PURPLE, ms=3, lw=1.3, label="compare medians")
ax2.set_xscale("log"); ax2.set_xticks(ns); ax2.set_xticklabels([str(v) for v in ns])
ax2.set_xlabel("seeds per configuration")
ax2.set_ylabel("P(A looks at least as good as B)")
ax2.set_ylim(0, 0.6)
ax2.axhline(0.05, color=lm.GRAY, lw=0.6, ls=":")
ax2.text(20, 0.065, "5%", fontsize=7, color=lm.GRAY, ha="right")
i3 = list(ns).index(3)
lm.annotate(ax2, f"3 seeds: wrong or tied\n{m['mean'][i3]:.0%} of the time", (3, m["mean"][i3]), (5.5, 0.42), color=lm.INK)
ax2.legend(loc="upper right", fontsize=7.5, bbox_to_anchor=(1.0, 1.02))
lm.save(fig, __file__, "ch08_seedstats")
print({k: np.round(v, 3).tolist() for k, v in m.items()}, A.mean(), B.mean(), iqm(A), iqm(B), np.median(A), np.median(B))
