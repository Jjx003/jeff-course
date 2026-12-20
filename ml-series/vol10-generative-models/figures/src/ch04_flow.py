"""Chapter 4: a RealNVP-style flow trained on two moons (synthetic 2-D data).

Eight affine coupling layers (alternating which coordinate is updated), each
with a 1-64-64-2 tanh MLP for (s, t); exact maximum likelihood with Adam,
batch 512, 3,000 steps, cosine learning-rate decay (ch04_common.RealNVP2D).
A second flow is trained with the log-determinant term dropped from the loss.
Produces:
  ch04_flow2d       z ~ N(0, I) pushed back through the layers, step by step
  ch04_flow_density data | learned density | samples
  ch04_logdet       held-out NLL with and without the log-det term, and where
                    each model sends the data in z-space
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import RealNVP2D, two_moons
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import lmstyle as lm

lm.setup(accent="C2185B")
rng = np.random.default_rng(0)
sampler = lambda n: two_moons(n, rng)
Xev = two_moons(4000, np.random.default_rng(99))

flow = RealNVP2D(K=8, H=64, seed=0)
hist = flow.fit(sampler, steps=3000, batch=512, lr=2e-3, eval_X=Xev, eval_every=50)
bad = RealNVP2D(K=8, H=64, seed=0)
hist_bad = bad.fit(sampler, steps=3000, batch=512, lr=2e-3, use_logdet=False,
                   eval_X=Xev, eval_every=50)
print(f"held-out NLL: start {hist[0, 1]:.3f}, end {hist[-1, 1]:.3f} nats; "
      f"no-logdet end {hist_bad[-1, 1]:.2f}")

# ------------------------------------------------------------ figure 1
zr = np.random.default_rng(5).standard_normal((3000, 2))
ang = (np.arctan2(zr[:, 1], zr[:, 0]) + np.pi) / (2 * np.pi)
rad = np.clip(np.hypot(zr[:, 0], zr[:, 1]) / 2.5, 0, 1)
cols = mcolors.hsv_to_rgb(np.stack([ang, 0.25 + 0.6 * rad, 0.95 - 0.35 * rad], 1))
_, inter = flow.inverse(zr, keep=True)
# grid lines in z, pushed back too
gl = np.linspace(-2.5, 2.5, 300)
lines = [np.stack([gl, c + 0 * gl], 1) for c in (-2, -1, 0, 1, 2)] + \
        [np.stack([c + 0 * gl, gl], 1) for c in (-2, -1, 0, 1, 2)]
lines_inter = [flow.inverse(L, keep=True)[1] for L in lines]

show = [0, 2, 4, 6, 8]
titles = ["(a) $\\mathbf{z}\\sim\\mathcal{N}(\\mathbf{0},\\mathbf{I})$", "(b) 2 layers undone",
          "(c) 4 layers", "(d) 6 layers", "(e) $\\mathbf{x}=\\mathbf{g}(\\mathbf{z})$, all 8"]
fig, axs = plt.subplots(1, 5, figsize=(lm.WIDTHS["wide"], 1.55),
                        gridspec_kw=dict(wspace=0.06))
for ax, k, t in zip(axs, show, titles):
    for Li in lines_inter:
        ax.plot(Li[k][:, 0], Li[k][:, 1], color="#A99FA5", lw=0.55, zorder=1)
    ax.scatter(inter[k][:, 0], inter[k][:, 1], c=cols, s=1.2, lw=0, zorder=2)
    ax.set_xlim(-3.1, 3.1); ax.set_ylim(-3.1, 3.1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#DDDDDD")
    ax.set_title(t, fontsize=7.8, pad=3)
lm.save(fig, __file__, "ch04_flow2d")

# ------------------------------------------------------------ figure 2
g = np.linspace(-2.6, 2.6, 260)
GX, GY = np.meshgrid(g, g)
dens = np.exp(flow.logp(np.stack([GX.ravel(), GY.ravel()], 1))).reshape(GX.shape)
xs, _ = flow.inverse(np.random.default_rng(8).standard_normal((1500, 2)))
data = two_moons(1500, np.random.default_rng(3))
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.62),
                        gridspec_kw=dict(wspace=0.08))
axs[0].scatter(data[:, 0], data[:, 1], s=1.5, lw=0, color=lm.INK, alpha=0.7)
axs[1].imshow(dens, origin="lower", extent=(g[0], g[-1], g[0], g[-1]),
              cmap=lm.cmap(), interpolation="bilinear")
axs[2].scatter(xs[:, 0], xs[:, 1], s=1.5, lw=0, color=lm.ACCENT, alpha=0.8)
for ax, t in zip(axs, ["(a) data", "(b) learned $p(\\mathbf{x})$", "(c) samples"]):
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#DDDDDD")
    ax.set_title(t, fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch04_flow_density")

# ------------------------------------------------------------ figure 3
Zg, _, _, _ = flow.forward(Xev)
Zb, _, _, _ = bad.forward(Xev)
print(f"z std with logdet {Zg.std(0)}, without {Zb.std(0)}")
obj = lambda Z: (0.5 * (Z ** 2).sum(1)).mean() + np.log(2 * np.pi)   # loss without log-det
Z0, _, _, _ = RealNVP2D(K=8, H=64, seed=0).forward(Xev)                 # same initialisation
print(f"broken flow's own objective: start {obj(Z0):.3f}, end {obj(Zb):.3f} "
      f"(floor log 2pi = {np.log(2 * np.pi):.3f})")
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.75),
                        gridspec_kw=dict(width_ratios=[1.6, 1, 1], wspace=0.35))
ax = axs[0]
ax.plot(hist[:, 0], hist[:, 1], color=lm.ACCENT, lw=1.5)
ax.plot(hist_bad[:, 0], hist_bad[:, 1], color=lm.CORAL, lw=1.5)
ax.set_xlabel("training step", labelpad=1); ax.set_ylabel("held-out NLL (nats)", labelpad=1)
ax.set_ylim(0, 16); ax.set_xticks([0, 1500, 3000])
ax.text(1500, hist_bad[30, 1] + 1.0, "log-det dropped", color=lm.CORAL, fontsize=7.5,
        ha="center")
ax.text(1500, hist[30, 1] + 1.0, "correct loss", color=lm.ACCENT, fontsize=7.5, ha="center")
ax.text(1500, hist_bad[30, 1] - 2.2, f"(its own loss fell\n{obj(Z0):.2f} \u2192 {obj(Zb):.2f})",
        color=lm.CORAL, fontsize=7, ha="center", va="top")
for ax, Z, t, c in [(axs[1], Zg, "(b) correct: $\\mathbf{f}(\\mathbf{x})$", lm.ACCENT),
                    (axs[2], Zb, "(c) dropped: $\\mathbf{f}(\\mathbf{x})$", lm.CORAL)]:
    th = np.linspace(0, 2 * np.pi, 200)
    for r in (1, 2):
        ax.plot(r * np.cos(th), r * np.sin(th), color="#CCCCCC", lw=0.6, ls=":")
    ax.scatter(Z[:, 0], Z[:, 1], s=1.0, lw=0, color=c, alpha=0.6)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#DDDDDD")
    ax.set_title(t, fontsize=8, pad=3)
axs[0].set_title("(a) training", fontsize=8, pad=3)
lm.annotate(axs[2], "all data in\na tiny dot", xy=(0.08, -0.08), xytext=(-2.7, -2.75),
            color=lm.CORAL)
lm.save(fig, __file__, "ch04_logdet")
