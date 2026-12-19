"""Chapter 3 margin figures.
ch03_relu : tanh vs ReLU and their derivatives (computed).
ch03_c3   : LeNet-5's C3 connection table (LeCun et al. 1998, Table I):
            which of the 6 S2 maps feed each of the 16 C3 maps."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

# ---- ReLU vs tanh
a = np.linspace(-4, 4, 801)
fig, (t, b) = plt.subplots(2, 1, figsize=(1.7, 2.45), sharex=True)
t.plot(a, np.tanh(a), color=lm.BLUE, lw=1.4)
t.plot(a, np.maximum(a, 0), color=lm.ACCENT, lw=1.4)
t.set_ylim(-1.3, 3.2); t.set_yticks([-1, 0, 1, 2, 3])
t.text(-3.9, 2.55, "unit output", fontsize=7, color="#555555")
t.text(1.25, 2.3, "ReLU", color=lm.ACCENT, fontsize=7.5)
t.text(1.7, 0.45, "tanh", color=lm.BLUE, fontsize=7.5)
b.plot(a, 1 - np.tanh(a) ** 2, color=lm.BLUE, lw=1.4)
b.plot(a[a < 0], 0 * a[a < 0], color=lm.ACCENT, lw=1.4)
b.plot(a[a > 0], 0 * a[a > 0] + 1, color=lm.ACCENT, lw=1.4)
sat = np.abs(a) > 2
b.fill_between(a, 0, 1.15, where=sat, color=lm.BLUE, alpha=0.08, lw=0)
b.text(2.95, 0.3, "tanh\nstalls", fontsize=6.5, color=lm.BLUE, ha="center")
b.set_ylim(-0.08, 1.2); b.set_yticks([0, 0.5, 1])
b.text(-3.9, 1.02, "slope", fontsize=7, color="#555555")
b.set_xlabel("pre-activation $a$", fontsize=7.5)
b.set_xticks([-4, -2, 0, 2, 4])
for ax in (t, b):
    ax.tick_params(labelsize=6.5)
    ax.axvline(0, color="#CCCCCC", lw=0.5, zorder=0)
fig.subplots_adjust(hspace=0.12)
lm.save(fig, __file__, "ch03_relu")

# ---- LeNet-5 C3 connection table: columns = C3 maps 0..15, rows = S2 maps 0..5
T = np.zeros((6, 16), int)
for j in range(6):                       # maps 0-5: three contiguous inputs
    for k in range(3):
        T[(j + k) % 6, j] = 1
for j in range(6):                       # maps 6-11: four contiguous inputs
    for k in range(4):
        T[(j + k) % 6, 6 + j] = 1
for j, rows in zip(range(12, 15), [(0, 1, 3, 4), (1, 2, 4, 5), (0, 2, 3, 5)]):
    T[list(rows), j] = 1                 # maps 12-14: four non-contiguous
T[:, 15] = 1                             # map 15: all six
print(T, T.sum(0), "weights", (T.sum(0) * 25 + 1).sum())
fig, ax = plt.subplots(figsize=(1.7, 1.05))
cmapc = np.where(T[..., None] == 1, np.array([[[0.686, 0.376, 0.102]]]), np.array([[[0.96, 0.95, 0.94]]]))
ax.imshow(cmapc, aspect="equal", interpolation="nearest")
ax.set_xticks([0, 6, 12, 15]); ax.set_xticklabels(["0", "6", "12", "15"], fontsize=5.5)
ax.set_yticks(range(6)); ax.set_yticklabels(range(6), fontsize=5.5)
ax.set_xticks(np.arange(-0.5, 16, 1), minor=True); ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="both", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("C3 map", fontsize=6.5, labelpad=1); ax.set_ylabel("S2 map", fontsize=6.5, labelpad=1)
lm.save(fig, __file__, "ch03_c3")
