"""Chapter 8, Section 3: sparsity patterns and what they cost to store.

ch08_patterns.pdf  four ways to zero out half of an 8 x 16 weight matrix
    (random magnitudes; seeded): unstructured (smallest |w| anywhere),
    2:4 (two smallest of every four consecutive weights in a row),
    4x4 blocks (blocks with the smallest norm), whole rows (neurons).
ch08_storage.pdf  bytes per ORIGINAL weight against density rho for 16-bit
    values:  dense 2;  CSR with 32-bit column indices 6*rho (+ row pointers,
    negligible for wide rows);  CSR with 16-bit indices 4*rho;  bitmap
    (1 bit per position) 2*rho + 1/8;  2:4 at rho = 1/2: (2*2 bytes +
    2*2 bits) / 4 = 1.125.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(4)
R, C = 8, 16
W = rng.normal(0, 1, (R, C))
A = np.abs(W)

m_un = (A >= np.median(A)).astype(float)
m_24 = np.zeros_like(A)
for i in range(R):
    for g in range(0, C, 4):
        keep = np.argsort(A[i, g:g + 4])[-2:]
        m_24[i, g + keep] = 1
m_blk = np.zeros_like(A)
norms = {(i, j): np.linalg.norm(W[i:i + 4, j:j + 4]) for i in range(0, R, 4) for j in range(0, C, 4)}
for (i, j) in sorted(norms, key=norms.get)[len(norms) // 2:]:
    m_blk[i:i + 4, j:j + 4] = 1
rn = np.linalg.norm(W, axis=1)
m_row = np.zeros_like(A)
m_row[np.argsort(rn)[R // 2:]] = 1

cm = LinearSegmentedColormap.from_list("w", ["#C9CED4", lm.ACCENT])
fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.45),
                        gridspec_kw=dict(wspace=0.12))
titles = ["(a) unstructured", "(b) 2:4 (two of every four)", r"(c) $4\times4$ blocks",
          "(d) whole rows (neurons)"]
for ax, M, t in zip(axs, [m_un, m_24, m_blk, m_row], titles):
    img = np.ones((R, C, 3))
    vals = cm(np.clip(A / 2.2, 0, 1))[:, :, :3]
    img[M > 0] = vals[M > 0]
    ax.imshow(img, interpolation="nearest")
    for x in np.arange(-0.5, C, 1):
        ax.axvline(x, color="white", lw=0.6)
    for yv in np.arange(-0.5, R, 1):
        ax.axhline(yv, color="white", lw=0.6)
    if "2:4" in t:
        for x in np.arange(3.5, C - 1, 4):
            ax.axvline(x, color=lm.CORAL, lw=0.9)
    if "blocks" in t:
        for x in np.arange(3.5, C - 1, 4):
            ax.axvline(x, color=lm.CORAL, lw=0.9)
        ax.axhline(3.5, color=lm.CORAL, lw=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.6)
    ax.set_title(t, fontsize=8.3)
lm.save(fig, __file__, "ch08_patterns")

# ---------------------------------------------------------------- storage
rho = np.linspace(0, 1, 201)
fig, ax = lm.figure("text", aspect=0.52)
ax.plot(rho, 2 + 0 * rho, color=lm.GRAY, lw=1.6)
ax.plot(rho, 6 * rho, color=lm.CORAL, lw=1.6)
ax.plot(rho, 4 * rho, color=lm.GOLD, lw=1.6)
ax.plot(rho, 2 * rho + 0.125, color=lm.PURPLE, lw=1.6)
ax.plot([0.5], [1.125], "o", color=lm.ACCENT, ms=6, zorder=5)
ax.text(0.53, 0.92, "2:4 format: 1.125 bytes,\nexactly a bitmap's cost", color=lm.ACCENT, fontsize=7.8, va="top")
ax.text(0.02, 2.08, "dense 16-bit (2 bytes)", color="#666666", fontsize=7.8)
ax.text(0.2, 2.9, "CSR, 32-bit\nindices", color=lm.CORAL, fontsize=7.8, va="center")
ax.text(0.615, 3.5, "CSR, 16-bit\nindices", color=lm.GOLD, fontsize=7.8, va="top")
ax.text(0.72, 1.28, "bitmap", color=lm.PURPLE, fontsize=7.8)
for x0, colr in [(1 / 3, lm.CORAL), (0.5, lm.GOLD)]:
    ax.plot([x0, x0], [0, 2], color=colr, lw=0.7, ls=":")
ax.text(1 / 3, -0.32, "1/3", ha="center", fontsize=7.5, color=lm.CORAL)
ax.text(0.5, -0.32, "1/2", ha="center", fontsize=7.5, color=lm.GOLD)
ax.set_xlim(0, 1); ax.set_ylim(0, 3.6)
ax.set_xticks([0, 0.25, 0.75, 1])
ax.set_xlabel(r"density $\rho$ (fraction of weights kept)", labelpad=8)
ax.set_ylabel("bytes per original weight")
lm.save(fig, __file__, "ch08_storage")
