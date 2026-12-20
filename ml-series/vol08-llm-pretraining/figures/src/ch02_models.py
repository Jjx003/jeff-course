"""Chapter 2: parameters vs. training tokens for published language models.

Figure ch02_models: each point is a model whose paper reports both its parameter
count N and its number of training tokens D. Diagonal lines mark constant
tokens-per-parameter ratios D/N. Sources: GPT-3 (Brown et al. 2020), Gopher
(Rae et al. 2021), PaLM (Chowdhery et al. 2022), Chinchilla (Hoffmann et al. 2022),
LLaMA (Touvron et al. 2023a), Llama 2 (Touvron et al. 2023b), Llama 3 / 3.1
(Meta 2024; "over 15T" tokens plotted as 15T), Pythia (Biderman et al. 2023).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
closed = [("GPT-3", 175e9, 300e9, (1.25, 0.72)), ("Gopher", 280e9, 300e9, (1.25, 1.18)),
          ("PaLM", 540e9, 780e9, (0.78, 1.45)), ("Chinchilla", 70e9, 1.4e12, (1.0, 0.72))]
llama = [("LLaMA", [(7e9, 1e12), (13e9, 1e12), (33e9, 1.4e12), (65e9, 1.4e12)], A),
         ("Llama 2", [(7e9, 2e12), (13e9, 2e12), (70e9, 2e12)], lm.CORAL),
         ("Llama 3", [(8e9, 15e12), (70e9, 15e12), (405e9, 15.6e12)], lm.BLUE)]
pythia = [70e6, 160e6, 410e6, 1.0e9, 1.4e9, 2.8e9, 6.9e9, 12e9]

fig, ax = lm.figure("text", aspect=0.66)
N = np.logspace(7.5, 12.2, 10)
for r, lab in [(1, "1 token\nper parameter"), (20, "20"), (200, "200"), (2000, "2000")]:
    ax.loglog(N, r * N, color="#DDDDDD", lw=0.8, zorder=0)
ax.set_xlim(4e7, 2e12)
ax.set_ylim(1e11, 4e13)
fig.canvas.draw()
p1 = ax.transData.transform((1e9, 1e11)); p2 = ax.transData.transform((1e10, 1e12))
ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
for r, x in [(1, 1.2e12), (20, 1.1e12), (200, 1.2e11), (2000, 1.3e10)]:
    ax.text(x, r * x * 1.12, f"$D/N={r}$", fontsize=7, color="#999999", rotation=ang,
            ha="center", va="bottom", rotation_mode="anchor")
ax.loglog(pythia, [300e9] * len(pythia), "o", color=lm.GREEN, ms=3.5, alpha=0.9)
ax.text(1.2e8, 3.9e11, "Pythia suite (2023)", color=lm.GREEN, fontsize=7.5)
for name, n, dd, (fx, fy) in closed:
    ax.loglog(n, dd, "s", color=lm.GRAY, ms=4.5)
    ax.text(n * fx, dd * fy, name, fontsize=7.5, color="#555555", ha="center", va="center")
for name, pts, c in llama:
    xs, ys = zip(*pts)
    ax.loglog(xs, ys, "o-", color=c, ms=4.2, lw=0.9)
for name, pts, c in llama:
    ax.text(pts[0][0] / 1.35, pts[0][1], name, color=c, fontsize=7.5, ha="right", va="center")
ax.text(4.05e11, 1.9e13, "405B", color=lm.BLUE, fontsize=7, ha="center")
ax.set_xlim(4e7, 2e12)
ax.set_ylim(1e11, 4e13)
ax.set_xlabel("parameters $N$")
ax.set_ylabel("training tokens $D$")
lm.save(fig, __file__, "ch02_models")
for name, n, dd, _ in closed:
    print(name, dd / n)
for name, pts, c in llama:
    print(name, [round(y / x) for x, y in pts])
