"""Chapter 5: diffusion on images and on a 2D toy cloud.

ch05_forward : the forward (noising) process at several steps t, for one
               synthetic landscape image (top) and the Swiss-roll toy data
               (bottom), using the DDPM linear schedule, x_t = sqrt(abar) x0
               + sqrt(1 - abar) eps.  Also small thumbnails ch05_thumb_*
               used inside the chapter's TikZ diagrams.
ch05_x0pred  : one run of ancestral DDPM sampling on the synthetic landscape
               dataset (N = 400 images), using the *exact* minimum-L_simple
               denoiser for that finite training set (a softmax-weighted
               average of training images).  Top: x_t.  Bottom: the
               denoiser's guess of the clean image, x0-hat(x_t).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch05_common import np, T, ALPHA, BETA, ABAR, abar, swiss_roll  # noqa: E402
from ch05_scenes import dataset, to_rgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")

# ------------------------------------------------------------------ forward
rng = np.random.default_rng(3)
img = dataset(1, seed=11)[0]
pts = swiss_roll(1500, np.random.default_rng(0))
ts = [0, 50, 100, 200, 300, 500, 1000]
e_img = rng.standard_normal(img.shape)
e_pts = rng.standard_normal(pts.shape)

fig, axs = plt.subplots(2, len(ts), figsize=(lm.WIDTHS["wide"], 2.1),
                        gridspec_kw=dict(wspace=0.08, hspace=0.06))
for j, t in enumerate(ts):
    ab = float(abar(t))
    xi = np.sqrt(ab) * img + np.sqrt(1 - ab) * e_img
    xp = np.sqrt(ab) * pts + np.sqrt(1 - ab) * e_pts
    a = axs[0, j]
    a.imshow(to_rgb(xi), interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(f"$t={t}$", fontsize=8.5, pad=3)
    b = axs[1, j]
    b.scatter(xp[:, 0], xp[:, 1], s=0.6, color=lm.ACCENT, alpha=0.55, lw=0)
    b.set_xlim(-2.7, 2.7); b.set_ylim(-2.7, 2.7); b.set_aspect("equal")
    b.set_xticks([]); b.set_yticks([])
    for s in b.spines.values():
        s.set_color("#cccccc"); s.set_visible(True); s.set_linewidth(0.5)
    b.text(0.5, -0.13, rf"$\sqrt{{\bar\alpha}}={np.sqrt(ab):.2f}$", transform=b.transAxes,
           ha="center", va="top", fontsize=7.5, color=lm.INK)
lm.save(fig, __file__, "ch05_forward")

# thumbnails for the TikZ diagrams (same image and same noise draw)
def thumb(arr, name):
    f = plt.figure(figsize=(0.6, 0.6))
    a = f.add_axes([0, 0, 1, 1]); a.imshow(to_rgb(arr), interpolation="nearest"); a.axis("off")
    f.savefig(pathlib.Path(__file__).resolve().parent.parent / f"{name}.pdf", bbox_inches=None, pad_inches=0)
    plt.close(f)


for t, name in [(0, "ch05_thumb_0"), (150, "ch05_thumb_tm1"), (170, "ch05_thumb_t"),
                (1000, "ch05_thumb_T"), (300, "ch05_thumb_mix")]:
    ab = float(abar(t))
    thumb(np.sqrt(ab) * img + np.sqrt(1 - ab) * e_img, name)
thumb(e_img, "ch05_thumb_eps")

# ------------------------------------------------------------------ x0 pred
X = dataset(400, seed=0).reshape(400, -1)
D = X.shape[1]
rng = np.random.default_rng(7)


def x0hat(x, t):
    ab = ABAR[t - 1]
    d2 = ((x[None, :] - np.sqrt(ab) * X) ** 2).sum(1)
    lw = -d2 / (2 * (1 - ab))
    w = np.exp(lw - lw.max()); w /= w.sum()
    return w @ X, w


show = [1000, 800, 700, 650, 600, 550, 400, 200, 100]
x = rng.standard_normal(D)
rows_x, rows_h, wmax = {}, {}, {}
for t in range(T, 0, -1):
    h, w = x0hat(x, t)
    if t in show:
        rows_x[t], rows_h[t], wmax[t] = x.copy(), h, w.max()
    ab, a, b = ABAR[t - 1], ALPHA[t - 1], BETA[t - 1]
    e = (x - np.sqrt(ab) * h) / np.sqrt(1 - ab)
    mean = (x - b / np.sqrt(1 - ab) * e) / np.sqrt(a)
    x = mean + (np.sqrt(b) * rng.standard_normal(D) if t > 1 else 0)
final = x
nearest = np.argmin(((X - final) ** 2).sum(1))
print("max weights:", {t: round(float(v), 3) for t, v in wmax.items()})
print("dist to nearest training image:", np.sqrt(((X[nearest] - final) ** 2).mean()))

fig, axs = plt.subplots(2, len(show) + 1, figsize=(lm.WIDTHS["wide"], 1.55),
                        gridspec_kw=dict(wspace=0.08, hspace=0.06,
                                         width_ratios=[1] * len(show) + [1.0]))
for j, t in enumerate(show):
    for i, im in enumerate([rows_x[t], rows_h[t]]):
        a = axs[i, j]
        a.imshow(to_rgb(im.reshape(40, 40, 3)), interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    axs[0, j].set_title(f"$t={t}$", fontsize=8.5, pad=3)
axs[0, 0].set_ylabel(r"$\mathbf{x}_t$", fontsize=9, rotation=0, labelpad=12, va="center")
axs[1, 0].set_ylabel(r"$\hat{\mathbf{x}}_0$", fontsize=9, rotation=0, labelpad=12, va="center")
# final sample and its nearest training image
a = axs[0, -1]; a.imshow(to_rgb(final.reshape(40, 40, 3)), interpolation="nearest")
a.set_title("sample", fontsize=8.5, pad=3, color=lm.ACCENT)
b = axs[1, -1]; b.imshow(to_rgb(X[nearest].reshape(40, 40, 3)), interpolation="nearest")
b.text(0.5, -0.08, "nearest training\nimage", transform=b.transAxes, ha="center", va="top",
       fontsize=7.5, color=lm.INK)
for a in (axs[0, -1], axs[1, -1]):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color(lm.ACCENT); s.set_linewidth(1.2)
lm.save(fig, __file__, "ch05_x0pred")
