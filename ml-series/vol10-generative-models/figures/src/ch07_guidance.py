"""Chapter 7: guidance on the labelled 2D toy (exact denoisers, ch07_common).

ch07_toy      : (a) the labelled data, (b) unconditional samples,
                (c) conditional samples (guidance scale s = 1), all from the
                DDPM ancestral sampler with the *ideal* noise predictors.
ch07_tilt     : 1D: classifier probability raised to the power s, and the
                tilted density p(x) p(c|x)^s (exact, by quadrature).
ch07_field    : at step t = 80, the unconditional score, the classifier
                gradient grad log q(coral | x_t), and their guided sum (s = 3).
ch07_cfg      : guided samples for each class at s = 0, 1, 2, 4, 8.
ch07_tradeoff : classifier confidence and blob-occupancy entropy vs s.
ch07_sdedit   : SDEdit on the toy: noise two "sketch" points to t0, denoise.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch07_common import (np, T, abar, MEANS, LABELS, VAR, sample_data, score,  # noqa: E402
                         class_posterior, grad_log_classifier, guided_sample, blob_of)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
COLS = [lm.CORAL, lm.BLUE, lm.GREEN]
NAMES = ["coral", "blue", "green"]
LIM = 1.45


def clean(ax, lim=LIM):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.5)


def ring(ax):
    """Faint outline of the data: 2-sigma circles around every blob."""
    th = np.linspace(0, 2 * np.pi, 80)
    for m in MEANS:
        ax.plot(m[0] + 2 * np.sqrt(VAR) * np.cos(th), m[1] + 2 * np.sqrt(VAR) * np.sin(th),
                color="#e4e4e4", lw=0.55, zorder=0)


def dots(ax, p, col, s=1.3, alpha=0.55):
    ax.scatter(p[:, 0], p[:, 1], s=s, color=col, alpha=alpha, lw=0, rasterized=True)


# ================================================================ ch07_toy
rng = np.random.default_rng(0)
data, lab, _ = sample_data(2400, rng)
unc, _ = guided_sample(1500, None, 0, np.random.default_rng(1))
cond = [guided_sample(600, c, 1.0, np.random.default_rng(10 + c))[0] for c in range(3)]

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.72), gridspec_kw=dict(wspace=0.07))
for c in range(3):
    dots(axs[0], data[lab == c], COLS[c])
axs[0].set_title("(a) labelled data", fontsize=8.5, pad=3)
ring(axs[1]); dots(axs[1], unc, "#6F747C")
axs[1].set_title(r"(b) unconditional", fontsize=8.5, pad=3)
ring(axs[2])
for c in range(3):
    dots(axs[2], cond[c], COLS[c])
axs[2].set_title(r"(c) conditional", fontsize=8.5, pad=3)
for ax in axs:
    clean(ax)
for c, (dx, dy, ha) in enumerate([(-1.36, 1.3, "left"), (-1.36, -1.3, "left"), (1.36, -1.3, "right")]):
    axs[0].text(dx, dy, NAMES[c], color=COLS[c], ha=ha, va="center", fontsize=8)
lm.save(fig, __file__, "ch07_toy")

# ================================================================ ch07_tilt
x = np.linspace(-5, 5, 2001)
dx = x[1] - x[0]
gauss = lambda x, m: np.exp(-0.5 * (x - m) ** 2) / np.sqrt(2 * np.pi)
px = 0.5 * gauss(x, -1) + 0.5 * gauss(x, 1)
pc = 1 / (1 + np.exp(-2 * x))                   # p(c = right | x) for means +-1, var 1
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.75), gridspec_kw=dict(wspace=0.32))
ss = [0, 1, 3, 10]
shades = [lm.GRAY, "#E8A3BE", "#D45A8A", lm.ACCENT]
ax = axs[0]
for s, col in zip(ss[1:], shades[1:]):
    ax.plot(x, pc ** s, color=col, lw=1.5, label=rf"$\gamma={s}$")
ax.legend(loc="upper left", handlelength=1.4, fontsize=7.5, borderaxespad=0.2)
ax.set_xlim(-3, 3); ax.set_ylim(-0.03, 1.08)
ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$p(c \mid x)^\gamma$")
ax.set_title("(a) the classifier, sharpened", fontsize=8.5, pad=3)
ax = axs[1]
stats = {}
for s, col in zip(ss, shades):
    d = px * pc ** s
    d /= d.sum() * dx
    m = (x * d).sum() * dx
    sd = np.sqrt(((x - m) ** 2 * d).sum() * dx)
    stats[s] = (m, sd)
    ax.plot(x, d, color=col, lw=1.6 if s else 1.3, ls="-" if s else "--")
    if s:
        ax.fill_between(x, d, color=col, alpha=0.07, lw=0)
ax.set_xlim(-4.5, 4.8); ax.set_ylim(0, 0.62)
ax.set_xlabel(r"$x$"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
lm.annotate(ax, r"$\gamma{=}0$: $p(x)$", xy=(-1.7, 0.17), xytext=(-4.5, 0.30), color=lm.GRAY)
ax.text(2.45, 0.53, r"$\gamma{=}10$", color=shades[3], fontsize=8, ha="left")
_d3 = px * pc ** 3; _d3 /= _d3.sum() * dx          # the gamma = 3 curve, to place its label
lm.annotate(ax, r"$\gamma{=}3$", xy=(2.3, float(np.interp(2.3, x, _d3))), xytext=(3.1, 0.38),
            color=shades[2])
lm.annotate(ax, r"$\gamma{=}1$: $p(x \mid c)$", xy=(0.3, 0.33), xytext=(-3.9, 0.45), color="#C77A9C")
ax.axvline(1, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
ax.set_title(r"(b) $p(x)\,p(c \mid x)^\gamma$, normalised", fontsize=8.5, pad=3)
print("tilt stats (mean, sd):", {k: (round(v[0], 3), round(v[1], 3)) for k, v in stats.items()})
lm.save(fig, __file__, "ch07_tilt")

# ================================================================ ch07_field
t = 80
ab = abar(t)
g = np.linspace(-1.3, 1.3, 15)
GX, GY = np.meshgrid(g, g)
grid = np.stack([GX.ravel(), GY.ravel()], 1)
f = np.linspace(-LIM, LIM, 160)
FX, FY = np.meshgrid(f, f)
fgrid = np.stack([FX.ravel(), FY.ravel()], 1)
# density of q(x_t) on the fine grid (for the background)
v = ab * VAR + 1 - ab
dens = np.exp(-((fgrid[:, None, :] - np.sqrt(ab) * MEANS[None]) ** 2).sum(-1) / (2 * v)).mean(1)
post = class_posterior(fgrid, t)[:, 0]
s_u = score(grid, t)
s_c = grad_log_classifier(grid, t, 0)
s_g = s_u + 3 * s_c
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.75), gridspec_kw=dict(wspace=0.07))
titles = [r"(a) $\nabla \log q(\mathbf{x}_t)$", r"(b) $\nabla \log q(\mathrm{coral} \mid \mathbf{x}_t)$",
          r"(c) (a) $+\ 3\times$(b)"]
fields = [(s_u, lm.GRAY), (s_c, lm.CORAL), (s_g, lm.ACCENT)]
for ax, ttl, (fld, col) in zip(axs, titles, fields):
    if ax is axs[1]:
        ax.contourf(FX, FY, post.reshape(FX.shape), levels=np.linspace(0, 1, 11),
                    cmap=lm.cmap() if False else plt.matplotlib.colors.LinearSegmentedColormap.from_list(
                        "c", ["#FFFFFF", "#F6C7B8"]), zorder=0)
        ax.contour(FX, FY, post.reshape(FX.shape), levels=[0.5], colors=[lm.CORAL], linewidths=0.6,
                   linestyles="--", zorder=1)
    else:
        ax.contourf(FX, FY, dens.reshape(FX.shape), levels=10, cmap=lm.cmap(), alpha=0.55, zorder=0)
    n = np.linalg.norm(fld, axis=1, keepdims=True)
    u = fld / np.maximum(n, 1e-9) * np.tanh(n / 3.0)[..., None].reshape(-1, 1)  # length saturates
    ax.quiver(grid[:, 0], grid[:, 1], u[:, 0], u[:, 1], color=col, angles="xy", scale_units="xy",
              scale=6.0, width=0.0075, headwidth=3.6, headlength=4, zorder=2)
    clean(ax)
    ax.set_title(ttl, fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch07_field")

# ================================================================ ch07_cfg
scales = [0, 1, 2, 4, 8]
fig, axs = plt.subplots(1, len(scales), figsize=(lm.WIDTHS["wide"], 1.5), gridspec_kw=dict(wspace=0.05))
for ax, s in zip(axs, scales):
    ring(ax)
    for c in range(3):
        y, _ = guided_sample(450, c, float(s), np.random.default_rng(100 + 7 * c + s))
        dots(ax, y, COLS[c] if s > 0 else lm.GRAY, s=1.1)
    clean(ax)
    ax.set_title(f"$\\gamma={s}$", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch07_cfg")

# ================================================================ ch07_tradeoff
grid_s = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12]
conf, ent = [], []
for s in grid_s:
    y, _ = guided_sample(1500, 0, s, np.random.default_rng(500))
    conf.append(class_posterior(y, 0)[:, 0].mean())
    occ = np.bincount(blob_of(y), minlength=9)[:3].astype(float)
    occ /= occ.sum()
    occ = occ[occ > 0]
    ent.append(-(occ * np.log(occ)).sum() / np.log(3))
print("tradeoff:", [(s, round(a, 3), round(b, 3)) for s, a, b in zip(grid_s, conf, ent)])
fig, ax = lm.figure("text", aspect=0.44)
ax.plot(grid_s, conf, color=lm.CORAL, marker="o", ms=3)
ax.plot(grid_s, ent, color=lm.PURPLE, marker="o", ms=3)
ax.set_xlabel(r"guidance scale $\gamma$")
ax.set_ylim(0.3, 1.04); ax.set_xlim(-0.3, 12.5)
ax.axvline(1, color="#bbbbbb", lw=0.6, ls=":")
ax.text(1.12, 0.36, "plain conditional", fontsize=7.5, color="#888888")
ax.text(8.0, 0.945, r"fidelity: mean $q(\mathrm{coral} \mid \mathbf{x}_0)$", color=lm.CORAL, fontsize=8, ha="center")
ax.text(7.0, 0.70, "diversity: spread over coral's\nthree blobs (1 = even)", color=lm.PURPLE,
        fontsize=8, ha="left", va="top")
lm.save(fig, __file__, "ch07_tradeoff")

# ================================================================ ch07_sdedit
inputs = [np.array([0.22, 0.38]), np.array([0.98, -0.9])]
in_cols = [lm.ACCENT, lm.PURPLE]
t0s = [0, 40, 120, 300, 1000]
fig, axs = plt.subplots(1, len(t0s), figsize=(lm.WIDTHS["wide"], 1.5), gridspec_kw=dict(wspace=0.05))
for ax, t0 in zip(axs, t0s):
    ring(ax)
    for k, (xin, col) in enumerate(zip(inputs, in_cols)):
        r = np.random.default_rng(900 + 31 * k + t0)
        n = 300
        if t0 == 0:
            out = np.repeat(xin[None], n, 0)
        else:
            ab0 = abar(t0)
            xt = np.sqrt(ab0) * xin[None] + np.sqrt(1 - ab0) * r.standard_normal((n, 2))
            out, _ = guided_sample(n, None, 0, r, x=xt, t_start=t0)
        dots(ax, out, col, s=1.4, alpha=0.6)
        ax.scatter([xin[0]], [xin[1]], marker="*", s=42, color="white", edgecolor=col, lw=0.8, zorder=5)
    clean(ax)
    ax.set_title(f"$t_0={t0}$" + (" (input)" if t0 == 0 else ""), fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch07_sdedit")
