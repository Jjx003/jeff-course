"""Chapter 5: tanh activations, layer by layer, for three initialisations.
A 10-layer tanh network of width 256 (no biases), 1,000 inputs x ~ N(0, I).
Rows: W ~ N(0, 0.01^2) (too small), Glorot N(0, 1/n) (n_in = n_out = n),
W ~ N(0, 1) (too large). Each panel: histogram of all activations in that layer."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
n, depth, B = 256, 10, 1000
show = [1, 2, 4, 7, 10]
rows = [("std 0.01", 0.01, lm.BLUE), ("Glorot", 1 / np.sqrt(n), lm.ACCENT), ("std 1", 1.0, lm.CORAL)]
fig, axes = plt.subplots(3, len(show), figsize=(lm.WIDTHS["wide"], 3.1), sharex=True,
                         gridspec_kw=dict(hspace=0.55, wspace=0.12))
bins = np.linspace(-1, 1, 81)
for r, (name, std, col) in enumerate(rows):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((B, n))
    for l in range(1, depth + 1):
        h = np.tanh(h @ (rng.standard_normal((n, n)) * std).T)
        if l in show:
            ax = axes[r, show.index(l)]
            cnt, e = np.histogram(h.ravel(), bins=bins)
            ax.fill_between(0.5 * (e[1:] + e[:-1]), cnt / cnt.max(), step="mid", color=col, alpha=0.85, lw=0.8 if r == 2 else 0, edgecolor=col)
            ax.set_ylim(0, 1.5); ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xlim(-1.05, 1.05); ax.set_xticks([-1, 0, 1])
            sd = h.std()
            txt = f"std {sd:.2f}" if sd > 0.01 else (r"std $%s\times10^{%d}$" % (f"{sd / 10 ** np.floor(np.log10(sd)):.0f}", np.floor(np.log10(sd))))
            ax.text(0.98, 0.97, txt, transform=ax.transAxes, fontsize=7, ha="right", va="top",
                    color="#555555")
            if r == 0: ax.set_title(f"layer {l}", fontsize=8.5)
            print(name, l, h.std())
    axes[r, 0].text(-0.08, 0.5, name, transform=axes[r, 0].transAxes, fontsize=8.5, color=col,
                    ha="right", va="center", rotation=90)
for ax in axes[-1]: ax.set_xlabel(r"$h$", labelpad=0)
lm.save(fig, __file__, "ch05_tanhlayers")
