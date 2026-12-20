"""Chapter 5: a real (tiny) DDPM trained in NumPy on the 2D Swiss roll.

Model: MLP [x (2) ++ sinusoidal emb(t) (32)] -> 96 -> 96 -> 96 -> 2, SiLU,
trained with L_simple (epsilon prediction), DDPM linear schedule, T = 1000,
Adam lr 2e-3 with cosine decay, batch 256, 20,000 steps (ch05_common).

ch05_toy_sample : ancestral sampling, 2,000 points, snapshots of x_t.
ch05_toy_field  : the learned denoising direction -eps_theta(x, t) on a grid
                  at three noise levels, over samples of q_t (gray).
ch05_toy_loss   : margin plot, the trained model's L_simple per step t
                  (Monte Carlo, 3,000 draws per t), and the best achievable value on
                  the same draws (exact posterior mean of eps, by quadrature).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch05_common import np, T, abar, swiss_roll, train, sample, eps_net  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
rng = np.random.default_rng(0)
net, losses = train(rng, iters=20000, batch=256, h=96)
print("final smoothed training loss", losses[-1, 2])


def clean(ax, lim=2.0):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.5)


# ------------------------------------------------------------ sampling strip
keep = [T, 600, 400, 250, 120, 40, 0]
xT = np.random.default_rng(1).standard_normal((2000, 2))
_, snaps = sample(net, 2000, np.random.default_rng(2), keep=keep, x=xT)
data = swiss_roll(2000, np.random.default_rng(9))
fig, axs = plt.subplots(1, len(keep) + 1, figsize=(lm.WIDTHS["wide"], 1.05),
                        gridspec_kw=dict(wspace=0.06))
for ax, t in zip(axs, keep):
    p = snaps[t]
    ax.scatter(p[:, 0], p[:, 1], s=0.5, color=lm.ACCENT, alpha=0.6, lw=0)
    clean(ax, 2.6)
    ax.set_title(f"$t={t}$", fontsize=8.5, pad=2)
ax = axs[-1]
ax.scatter(data[:, 0], data[:, 1], s=0.5, color=lm.GREEN, alpha=0.6, lw=0)
clean(ax, 2.6)
ax.set_title("real data", fontsize=8.5, pad=2, color=lm.GREEN)
lm.save(fig, __file__, "ch05_toy_sample")

# ------------------------------------------------------------ field
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.62), gridspec_kw=dict(wspace=0.06))
g = np.linspace(-1.75, 1.75, 13)
GX, GY = np.meshgrid(g, g)
grid = np.stack([GX.ravel(), GY.ravel()], 1)
r2 = np.random.default_rng(3)
for ax, t in zip(axs, [400, 50, 10]):
    ab = float(abar(t))
    x0 = swiss_roll(1500, r2)
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * r2.standard_normal(x0.shape)
    ax.scatter(xt[:, 0], xt[:, 1], s=0.7, color=lm.BLUE, alpha=0.5, lw=0)
    e = eps_net(net, grid, np.full(len(grid), t))
    d = -e / np.sqrt(1 - ab)                         # direction towards cleaner data
    mag = np.linalg.norm(d, axis=1, keepdims=True)
    cap = np.percentile(mag, 50)
    u = d / (mag + 1e-9) * np.minimum(mag, cap) / cap   # lengths capped for legibility
    ax.quiver(grid[:, 0], grid[:, 1], u[:, 0], u[:, 1], color=lm.ACCENT, angles="xy",
              scale_units="xy", scale=4.2, width=0.0065, headwidth=3.8, headlength=4.2, alpha=0.95)
    clean(ax, 1.95)
    ax.set_title(f"$t={t}$" + ("  (noisy)" if t == 400 else "  (nearly clean)" if t == 10 else ""),
                 fontsize=8.5, pad=2)
lm.save(fig, __file__, "ch05_toy_field")

# ------------------------------------------------------------ per-t loss
ts = np.unique(np.round(np.geomspace(1, T, 30)).astype(int))
# Exact posterior mean of x0 for the Swiss roll: x0 = r(u) + 0.02 n, u ~ U[1.5pi, 4.5pi],
# integrated over u on a fine grid; given u, (x0, x_t) are jointly Gaussian.
ug = np.linspace(1.5 * np.pi, 4.5 * np.pi, 6000)
RU = np.stack([ug * np.cos(ug), ug * np.sin(ug)], 1) / 10.0
s2 = 0.02 ** 2


def eps_opt(xt, ab):
    v = ab * s2 + 1 - ab
    out = np.zeros_like(xt)
    for i in range(0, len(xt), 500):
        xb = xt[i:i + 500]
        d2 = ((xb[:, None, :] - np.sqrt(ab) * RU[None]) ** 2).sum(-1)
        lw_ = -d2 / (2 * v); w = np.exp(lw_ - lw_.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        m = w @ RU                                               # E[r(u) | x_t]
        x0h = m + np.sqrt(ab) * s2 / v * (xb - np.sqrt(ab) * m)  # E[x0 | x_t]
        out[i:i + 500] = (xb - np.sqrt(ab) * x0h) / np.sqrt(1 - ab)
    return out


r3 = np.random.default_rng(4)
lt, lo = [], []
for t in ts:
    x0 = swiss_roll(3000, r3)
    e = r3.standard_normal(x0.shape)
    ab = float(abar(t))
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * e
    lt.append(((eps_net(net, xt, np.full(len(xt), t)) - e) ** 2).sum(1).mean())
    lo.append(((eps_opt(xt, ab) - e) ** 2).sum(1).mean())     # same draws: a fair comparison
lt, lo = np.array(lt), np.array(lo)
print("per-t loss trained:", dict(zip(ts[::5].tolist(), np.round(lt[::5], 3).tolist())))
print("per-t loss optimal:", dict(zip(ts[::5].tolist(), np.round(lo[::5], 3).tolist())))
print("min gap", (lt - lo).min())
to = ts
fig, ax = lm.figure("margin", aspect=0.85)
ax.semilogx(ts, lt, color=lm.ACCENT, lw=1.5)
ax.axhline(2, color=lm.GRAY, lw=0.7, ls=":")
ax.semilogx(to, lo, color=lm.INK, lw=0.9, ls=(0, (1.5, 1.5)))
ax.text(6, 0.3, "best\npossible", fontsize=7, color=lm.INK)
ax.text(1.3, 0.85, "trained", fontsize=7, color=lm.ACCENT)
ax.set_xlim(1, T); ax.set_ylim(0, 2.15)
ax.set_yticks([0, 1, 2]); ax.tick_params(labelsize=7)
ax.set_xlabel("step $t$", fontsize=7.5, labelpad=1)
ax.text(30, 1.72, "guess $\\epsilon=\\mathbf{0}$", fontsize=7, color=lm.GRAY)
lm.save(fig, __file__, "ch05_toy_loss")
