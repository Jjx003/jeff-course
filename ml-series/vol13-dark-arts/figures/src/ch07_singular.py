"""Ch07: the smallest singular value of a random n x p matrix collapses at n = p."""
import sys, pathlib
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

P = 100
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.75, wspace=0.3)
for j, n in enumerate((50, 100, 200)):
    ax = fig.add_subplot(gs[0, j])
    sv = np.concatenate([np.linalg.svd(rng.standard_normal((n, P)), compute_uv=False) for _ in range(40)])
    ax.hist(sv, bins=np.linspace(0, 25, 51), color=lm.ACCENT if n == 100 else lm.GRAY,
            alpha=0.75, density=True, lw=0)
    for edge in (abs(np.sqrt(n) - np.sqrt(P)), np.sqrt(n) + np.sqrt(P)):
        ax.axvline(edge, color=lm.CORAL, lw=0.9, ls="--")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 0.13)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"({'abc'[j]}) $N={n}$, $D={P}$", loc="left")
    ax.set_xlabel("singular value", fontsize=8)
    if n == 100:
        lm.annotate(ax, "piles up near zero", (0.7, 0.068), (2.0, 0.108), color=lm.CORAL)

ax = fig.add_subplot(gs[1, :])
ns = np.arange(20, 301, 5)
smin = np.array([[np.linalg.svd(rng.standard_normal((n, P)), compute_uv=False).min() for _ in range(20)] for n in ns])
lo, med, hi = np.percentile(smin, [10, 50, 90], axis=1)
ax.fill_between(ns, lo, hi, color=lm.ACCENT, alpha=0.2, lw=0)
ax.plot(ns, med, "o", ms=2.6, color=lm.ACCENT)
nn = np.linspace(20, 300, 400)
ax.plot(nn, np.abs(np.sqrt(nn) - np.sqrt(P)), color=lm.CORAL, lw=1.3, ls="--")
ax.text(232, 3.3, r"$|\sqrt{N}-\sqrt{D}\,|$", color=lm.CORAL, fontsize=8.5)
ax.text(165, 0.35, "simulated smallest singular value\n(median, 10th–90th percentile)", color=lm.ACCENT, fontsize=7.5)
ax.axvline(P, color=lm.GRAY, lw=0.7, ls=":")
ax.set_xlim(20, 300)
ax.set_ylim(0, 7.5)
ax.set_xlabel(r"number of rows $N$ (with $D=100$ columns)")
ax.set_ylabel(r"$s_{\min}(\mathbf{X})$")
ax.set_title("(d) the weakest direction of the data", loc="left")
lm.save(fig, __file__, "ch07_singular")
