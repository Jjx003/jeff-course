"""Chapter 7: in training mode, batch norm's output for an example depends
on which other examples share its batch. A feature whose values over the
dataset follow a skewed synthetic distribution (a ReLU of a shifted Gaussian
plus noise, 10,000 values); one fixed example sits exactly one population
standard deviation above the population mean. For each batch size B we draw
4,000 random batches containing that example and record its normalised value
x-hat. Dashed: the value inference mode would give, 1.0."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(0)
pop = np.maximum(rng.normal(0.3, 1.0, 10000), 0) + rng.normal(0, 0.1, 10000)
mu, sd = pop.mean(), pop.std()
x0 = mu + sd
fig, ax = lm.figure("text", aspect=0.5)
Bs = [4, 16, 64, 256]
cols = [lm.CORAL, lm.GOLD, lm.GREEN, lm.ACCENT]
bins = np.linspace(-0.5, 2.5, 121)
for i, (B, col) in enumerate(zip(Bs, cols)):
    vals = []
    for _ in range(4000):
        b = np.r_[x0, rng.choice(pop, B - 1, replace=False)]
        vals.append((x0 - b.mean()) / np.sqrt(b.var() + 1e-5))
    vals = np.array(vals)
    h, e = np.histogram(vals, bins=bins, density=True)
    h = h / h.max() * 0.85
    base = (len(Bs) - 1 - i) * 1.0
    ax.fill_between(0.5 * (e[1:] + e[:-1]), base, base + h, color=col, alpha=0.35, lw=0, step="mid")
    ax.step(0.5 * (e[1:] + e[:-1]), base + h, color=col, lw=1.0, where="mid")
    ax.text(-0.45, base + 0.15, f"$B={B}$", color=col, fontsize=8)
    print(B, "mean", vals.mean().round(3), "std", vals.std().round(3), "range", np.percentile(vals, [5, 95]).round(2))
ax.axvline(1.0, color=lm.INK, lw=0.8, ls=(0, (3, 2)))
ax.text(1.03, 3.85, "inference mode: 1.0", fontsize=7.5, color=lm.INK)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 4.1)
ax.set_xlabel(r"normalised value $\hat{x}$ of the same example, over random batches")
lm.save(fig, __file__, "ch07_bnnoise")
