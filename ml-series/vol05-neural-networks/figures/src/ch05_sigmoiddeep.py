"""Chapter 5: a 10-layer sigmoid network at initialisation.
Width 100, inputs x ~ N(0, I), random labels, logistic loss, batch 500.
(a) distribution of each layer's activations with the classic init
    W ~ U(-1/sqrt(n), 1/sqrt(n)): everything piles up near 0.5;
(b) RMS weight gradient per layer, for the classic init and for weights
    four times... larger (std 4/sqrt(n)), on a log scale."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
sig = lambda a: 1 / (1 + np.exp(-a))

def run(init, depth=10, n=100, B=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((B, n)); y = rng.integers(0, 2, B)
    Ws = [init(rng, (n, n)) for _ in range(depth)] + [init(rng, (1, n))]
    hs, As = [X], []
    for l, W in enumerate(Ws):
        a = hs[-1] @ W.T; As.append(a); hs.append(sig(a) if l < depth else a)
    p = sig(As[-1][:, 0]); d = ((p - y) / B)[:, None]
    g = [None] * len(Ws)
    for l in range(len(Ws) - 1, -1, -1):
        g[l] = d.T @ hs[l]
        if l > 0: d = (d @ Ws[l]) * hs[l] * (1 - hs[l])
    return [np.sqrt(np.mean(gi ** 2)) for gi in g[:-1]], hs[1:-1]

classic = lambda rng, shp: rng.uniform(-1, 1, shp) / np.sqrt(shp[1])
big = lambda rng, shp: rng.standard_normal(shp) * 4 / np.sqrt(shp[1])
g_c, hs_c = run(classic)
g_b, hs_b = run(big)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.35))
ax = fig.add_axes([0.08, 0.17, 0.40, 0.68])
bins = np.linspace(0, 0.25, 101); mid = 0.5 * (bins[1:] + bins[:-1])
for hs, col, a in ((hs_b, lm.GOLD, 0.5), (hs_c, lm.ACCENT, 0.6)):
    sp = np.concatenate([(h * (1 - h)).ravel() for h in hs])      # sigma'(a) = h(1-h)
    cnt, _ = np.histogram(sp, bins=bins, density=True)
    ax.fill_between(mid, 0, cnt, color=col, alpha=a, lw=0, step="mid")
    print("mean slope", sp.mean(), "frac < 0.05:", np.mean(sp < 0.05))
ax.set_yscale("log"); ax.set_ylim(0.05, 6000)
ax.set_xlim(0, 0.26); ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
ax.set_xticklabels(["0", ".05", ".10", ".15", ".20", ".25"])
ax.set_yticks([]); ax.tick_params(axis="y", which="both", left=False, labelleft=False); ax.spines["left"].set_visible(False)
ax.set_xlabel(r"local slope $\sigma'(a)$", labelpad=1)
lm.annotate(ax, "classic init:\nall slopes\njust under $\\frac{1}{4}$", xy=(0.244, 900), xytext=(0.105, 250), color=lm.ACCENT)
lm.annotate(ax, "std $4/\\sqrt{n}$: many\nsaturated units", xy=(0.012, 9), xytext=(0.004, 40), color=lm.WARN)
fig.text(0.08, 0.98, "(a) slopes in all hidden layers", fontsize=8.5, va="top")

ax = fig.add_axes([0.60, 0.17, 0.38, 0.68])
L = np.arange(1, 11)
ax.semilogy(L, g_c, color=lm.CORAL, marker="o", ms=3)
ax.semilogy(L, g_b, color=lm.GOLD, marker="o", ms=3)
ax.set_xticks([1, 4, 7, 10]); ax.set_xlabel(r"layer $\ell$", labelpad=1)
ax.set_ylim(3e-12, 3e-2)
ax.set_yticks([1e-11, 1e-8, 1e-5, 1e-2])
ax.text(5.2, 5e-10, "classic init", color=lm.CORAL, fontsize=8, rotation=0)
ax.text(1.2, 2.5e-4, r"std $4/\sqrt{n}$", color=lm.GOLD, fontsize=8)
fig.text(0.60, 0.98, "(b) RMS weight gradient", fontsize=8.5, va="top")
print("ratios", g_c[-1] / g_c[0], g_b[-1] / g_b[0], [g_c[i + 1] / g_c[i] for i in range(9)])
lm.save(fig, __file__, "ch05_sigmoiddeep")
