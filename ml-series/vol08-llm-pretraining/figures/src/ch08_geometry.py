"""Chapter 8: room for many almost-orthogonal directions in high dimension.
(a) distribution of the cosine between two random directions in d dims;
(b) the largest |cosine| among N random directions, as N grows.
Also writes the margin figure for the two-feature worked example:
expected loss of 'dedicate' vs 'superpose' as a function of feature density."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                               gridspec_kw=dict(wspace=0.38))
dims = [(3, lm.GOLD), (30, lm.BLUE), (300, lm.CORAL), (3000, A)]
bins = np.linspace(-1, 1, 161)
for d, col in dims:
    u = rng.normal(size=(40000, d)).astype(np.float32)
    v = rng.normal(size=(40000, d)).astype(np.float32)
    cs = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
    h, e = np.histogram(cs, bins=bins, density=True)
    ax1.plot(0.5 * (e[1:] + e[:-1]), h, color=col, lw=1.4)
    print(d, "std of cos", cs.std(), "1/sqrt(d)", 1 / np.sqrt(d))
ax1.text(0.62, 0.24, "$d=3$", color=lm.GOLD, fontsize=7.5)
ax1.text(0.33, 0.9, "$d=30$", color=lm.BLUE, fontsize=7.5)
ax1.text(0.12, 6.0, "$d=300$", color=lm.CORAL, fontsize=7.5)
ax1.text(0.05, 19.0, "$d=3000$", color=A, fontsize=7.5)
ax1.set_yscale("log"); ax1.set_ylim(0.1, 40)
ax1.set_xlim(-1, 1)
ax1.set_xlabel("cosine between two\nrandom directions", fontsize=8)
ax1.set_ylabel("density (log scale)", fontsize=8)
ax1.set_title("(a)", fontsize=8.5, loc="left")

Ns = np.unique(np.logspace(1, np.log10(4000), 14).astype(int))
for d, col in [(30, lm.BLUE), (300, lm.CORAL), (3000, A)]:
    U = rng.normal(size=(Ns[-1], d)).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    G = np.abs(U @ U.T); np.fill_diagonal(G, 0)
    mx = [G[:N, :N].max() for N in Ns]
    ax2.plot(Ns, mx, color=col, lw=1.5)
    ax2.text(Ns[-1] * 1.12, mx[-1], f"$d={d}$", color=col, fontsize=7.5, va="center")
ax2.set_xscale("log")
ax2.set_xlim(10, 4000 * 4)
ax2.set_ylim(0, 1)
ax2.set_xlabel("number of random directions $N$", fontsize=8)
ax2.set_ylabel("largest |cosine| in the set", fontsize=8)
ax2.set_title("(b)", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch08_geometry")

# ---- margin figure: two features, one dimension -------------------------
p = np.linspace(0, 1, 400)
loss_ded = p / 3 - p ** 2 / 4
loss_sup = p ** 2 / 3
fig, ax = lm.figure("margin", aspect=0.95)
ax.fill_between(p, 0, 0.36, where=p < 4 / 7, color=lm.GOLD, alpha=0.15, lw=0)
ax.plot(p, loss_ded, color=lm.BLUE, lw=1.5)
ax.plot(p, loss_sup, color=A, lw=1.5)
ax.axvline(4 / 7, color="#888", lw=0.6, ls=":")
ax.text(0.98, 0.045, "dedicate", color=lm.BLUE, fontsize=7.5, ha="right")
ax.text(0.86, 0.30, "superpose", color=A, fontsize=7.5, ha="right")
ax.text(0.03, 0.315, "superposition\nwins", fontsize=7, color=lm.WARN)
ax.set_xticks([0, 4 / 7, 1]); ax.set_xticklabels(["0", "4/7", "1"], fontsize=7)
ax.set_yticks([0, 0.1, 0.2, 0.3]); ax.tick_params(labelsize=7)
ax.set_xlabel("feature density $p$", fontsize=7.5)
ax.set_ylabel("expected loss", fontsize=7.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.36)
lm.save(fig, __file__, "ch08_twofeat")
