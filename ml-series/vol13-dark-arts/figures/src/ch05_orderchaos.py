"""Figure: order and chaos in deep random tanh networks.
(a) the correlation map, (b) simulated correlations through depth vs theory,
(c) the phase diagram (chi_1 over sigma_w^2, sigma_b^2)."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import numpy as np  # noqa: E402
import lmstyle as lm  # noqa: E402
import ch05_meanfield as mf  # noqa: E402

lm.setup(accent="9A6B12")
SB2 = 0.05
SETS = [(1.0, "ordered", lm.BLUE), (1.76, "critical", lm.ACCENT), (4.0, "chaotic", lm.CORAL)]

fig, axes = lm.figure("wide", aspect=0.36, ncols=3, gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
fig.subplots_adjust(wspace=0.42)

# (a) correlation map, drawn as the change per layer c_out - c_in
ax = axes[0]
cs = np.linspace(0, 1, 201)
ax.axhline(0, color=lm.GRAY, lw=0.8, ls=":")
for sw2, name, col in SETS:
    q = mf.qstar(sw2, SB2)
    ax.plot(cs, [mf.cmap(c, sw2, SB2, q) - c for c in cs], color=col, lw=1.6)
    cst = mf.cstar(sw2, SB2)
    ax.plot([cst], [0], "o", color=col, ms=4.5, zorder=5, clip_on=False)
for x0, x1, y, col in ((0.2, 0.62, 0.215, lm.BLUE), (0.05, 0.13, 0.04, lm.CORAL), (0.5, 0.25, -0.065, lm.CORAL)):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9))
ax.text(0.02, 0.255, "ordered: pushed up to 1", color=lm.BLUE, fontsize=7.5)
ax.text(0.22, -0.092, "chaotic: pulled to $c^*$", color=lm.CORAL, fontsize=7.5)
ax.text(0.5, 0.035, "critical", color=lm.ACCENT, fontsize=7.5)
ax.set_xlabel(r"correlation in, $c^{\ell}$")
ax.set_ylabel(r"change per layer, $c^{\ell+1}-c^{\ell}$")
ax.set_xlim(0, 1)
ax.set_ylim(-0.1, 0.28)
ax.set_title("(a) one layer", loc="left")

# (b) simulation through depth
ax = axes[1]
rng = np.random.default_rng(0)
N, L = 1000, 40
for sw2, name, col in SETS:
    for c0, ls in ((0.98, "-"), (0.3, "--")):
        # two unit-length-ish inputs with correlation c0
        a = rng.normal(size=N)
        b = c0 * a + np.sqrt(1 - c0 ** 2) * rng.normal(size=N)
        h1, h2 = a, b
        sim = [c0]
        for _ in range(L):
            W = rng.normal(size=(N, N)) * np.sqrt(sw2 / N)
            bias = rng.normal(size=N) * np.sqrt(SB2)
            h1, h2 = W @ np.tanh(h1) + bias, W @ np.tanh(h2) + bias
            sim.append(h1 @ h2 / np.sqrt((h1 @ h1) * (h2 @ h2)))
        # theory: iterate the length and correlation maps from the same start
        q1 = q2 = 1.0
        c = c0
        th = [c0]
        for _ in range(L):
            u1 = np.sqrt(q1) * mf._Z1
            u2 = np.sqrt(q2) * (c * mf._Z1 + np.sqrt(max(1 - c * c, 0)) * mf._Z2)
            q12 = sw2 * np.sum(mf._W2 * np.tanh(u1) * np.tanh(u2)) + SB2
            q1 = sw2 * np.sum(mf._w * np.tanh(np.sqrt(q1) * mf._z) ** 2) + SB2
            q2 = q1
            c = q12 / q1
            th.append(c)
        ax.plot(range(L + 1), th, color=col, lw=1.4, ls=ls)
        ax.plot(range(0, L + 1, 3), np.array(sim)[::3], "o", color=col, ms=2.6, mfc="white", mew=0.8)
ax.set_xlabel(r"layer $\ell$")
ax.set_ylabel(r"correlation $c^{\ell}$")
ax.set_ylim(0, 1.04)
ax.set_xlim(0, L)
for y, txt, col in ((1.07, "ordered", lm.BLUE), (0.86, "critical", lm.ACCENT), (0.25, "chaotic", lm.CORAL)):
    ax.text(L - 0.5, y, txt, color=col, fontsize=7.5, ha="right", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
ax.set_ylim(0, 1.12)
ax.set_title("(b) forty layers", loc="left")

# (c) phase diagram
ax = axes[2]
sw = np.linspace(0.5, 4.2, 60)
sb = np.linspace(0.0, 0.3, 40)
X = np.array([[mf.chi1(a, b) for a in sw] for b in sb])
im = ax.contourf(sw, sb, np.log(X), levels=np.linspace(-1.0, 0.45, 30), cmap=lm.cmap("diverging"), extend="both")
ax.contour(sw, sb, X, levels=[1.0], colors=[lm.INK], linewidths=1.2)
for sw2, name, col in SETS:
    ax.plot([sw2], [SB2], "o", color="white", mec=col, mew=1.6, ms=5.5)
ax.text(0.58, 0.15, "ordered\n$\\chi_1<1$", fontsize=8, color=lm.INK)
ax.text(2.9, 0.2, "chaotic\n$\\chi_1>1$", fontsize=8, color=lm.INK)
ax.set_xlabel(r"weight variance $\sigma_w^2$")
ax.set_ylabel(r"bias variance $\sigma_b^2$")
ax.set_title("(c) the phase diagram", loc="left")
lm.save(fig, __file__, "ch05_orderchaos")
