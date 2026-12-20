"""Chapter 7: figures built on a procedurally drawn scene, "a red ball on
green grass" (a synthetic stand-in for a photo; no real dataset used).

ch07_latent : a *linear* autoencoder with the shapes of Stable Diffusion's
              (downsampling factor f = 8, 4 latent channels): PCA on 8x8x3
              patches of 40 random scenes, top 4 components.  Shows (a) a
              256x256 test scene, (b) its 32x32x4 latent, (c) the decoding.
ch07_xattn  : the mechanics of cross-attention on that scene: hand-built
              feature vectors at each of 32x32 positions (queries) attend
              over the prompt's token keys; we plot each token's attention
              weight at every position (each position's weights sum to 1).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
S = 256


def scene(rng, S=S, masks=False):
    yy, xx = np.mgrid[0:S, 0:S] / (S - 1.0)
    top, bot = np.array([0.25, 0.45, 0.80]), np.array([0.72, 0.86, 0.98])
    img = top * (1 - yy[..., None]) + bot * yy[..., None]
    # grass with a wavy horizon and fine blade texture
    hor = 0.58 + 0.04 * rng.standard_normal() + 0.03 * np.sin(2 * np.pi * (1.3 * xx + rng.random()))
    grass = np.clip((yy - hor) * S / 2 + 0.5, 0, 1)
    tex = rng.standard_normal((S, S // 2)).repeat(2, 1) * 0.06
    tex = tex + 0.04 * np.sin(2 * np.pi * xx * 60 + 3 * rng.standard_normal((S, 1)))
    gcol = np.array([0.24, 0.58, 0.24]) * (0.85 + 0.3 * rng.random())
    gimg = np.clip(gcol + tex[..., None] * np.array([0.6, 1.0, 0.5]) - 0.12 * (yy[..., None] - hor[..., None]), 0, 1)
    img = img * (1 - grass[..., None]) + gimg * grass[..., None]
    # red ball resting on the grass, with simple shading
    r = 0.11 + 0.04 * rng.random()
    cx = 0.25 + 0.5 * rng.random()
    cy = float(np.interp(cx, xx[0], hor[0])) + 0.05 - r * 0.2 + 0.05 * rng.random()
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ball = np.clip((r - d) * S + 0.5, 0, 1)
    light = np.clip(1.15 - 1.6 * np.sqrt((xx - cx + 0.35 * r) ** 2 + (yy - cy + 0.35 * r) ** 2) / r * 0.5, 0.45, 1.15)
    bcol = np.array([0.85, 0.12, 0.12])[None, None] * light[..., None]
    img = img * (1 - ball[..., None]) + np.clip(bcol, 0, 1) * ball[..., None]
    img = np.clip(img, 0, 1)
    if masks:
        return img, dict(ball=ball, grass=grass * (1 - ball), sky=(1 - grass) * (1 - ball))
    return img


def patches(img, f=8):
    H, W, C = img.shape
    return img.reshape(H // f, f, W // f, f, C).transpose(0, 2, 1, 3, 4).reshape(H // f, W // f, f * f * C)


def unpatch(P, f=8, C=3):
    h, w, _ = P.shape
    return P.reshape(h, w, f, f, C).transpose(0, 2, 1, 3, 4).reshape(h * f, w * f, C)


# ======================================================= ch07_latent
rng = np.random.default_rng(3)
train = np.concatenate([patches(scene(rng)).reshape(-1, 192) for _ in range(40)])
mu = train.mean(0)
U, sv, Vt = np.linalg.svd(train - mu, full_matrices=False)
E = Vt[:4]                                    # encoder rows (4 x 192); decoder = E.T
test, M = scene(np.random.default_rng(11), masks=True)
P = patches(test)
Z = (P - mu) @ E.T                            # (32, 32, 4) latent
rec = np.clip(unpatch(Z @ E + mu), 0, 1)
var_kept = (sv[:4] ** 2).sum() / (sv ** 2).sum()
mse = ((rec - test) ** 2).mean()
print(f"latent {Z.shape}; values {test.size} -> {Z.size} (x{test.size / Z.size:.0f}); "
      f"variance kept {var_kept:.3f}; recon MSE {mse:.4f}")

fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.62))
gs = fig.add_gridspec(2, 5, width_ratios=[2, 1, 1, 0.12, 2], wspace=0.06, hspace=0.06)
ax = fig.add_subplot(gs[:, 0]); ax.imshow(test, interpolation="nearest")
ax.set_title(r"(a) image $256{\times}256{\times}3$", fontsize=8.5, pad=3)
ax.set_xticks([]); ax.set_yticks([])
div = LinearSegmentedColormap.from_list("d", ["#2E86AB", "#F7F7F7", lm.ACCENT])
for k in range(4):
    a = fig.add_subplot(gs[k // 2, 1 + k % 2])
    z = Z[..., k]
    m = np.abs(z).max()
    a.imshow(z, cmap=div if k else "gray", vmin=-m if k else None, vmax=m if k else None, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True); s.set_color("#999999"); s.set_linewidth(0.5)
    if k == 0:
        a.set_title(r"(b) latent $32{\times}32{\times}4$", fontsize=8.5, pad=3, loc="left")
ax = fig.add_subplot(gs[:, 4]); ax.imshow(rec, interpolation="nearest")
ax.set_title("(c) decoded", fontsize=8.5, pad=3)
ax.set_xticks([]); ax.set_yticks([])
lm.save(fig, __file__, "ch07_latent")

# ======================================================= ch07_xattn
# 32x32 positions; feature d = 8.  Concept directions (orthonormal):
d = 8
Q_, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((d, d)))
u = dict(ball=Q_[0], red=Q_[1], grass=Q_[2], green=Q_[3], sky=Q_[4], blue=Q_[5], bias=Q_[6])
g = 32
down = lambda m: m.reshape(g, S // g, g, S // g).mean((1, 3))
mb, mg, ms = down(M["ball"]), down(M["grass"]), down(M["sky"])
noise = 0.07 * np.random.default_rng(6).standard_normal((g, g, d))
H = (mb[..., None] * (u["ball"] + u["red"]) + mg[..., None] * (u["grass"] + u["green"])
     + ms[..., None] * (u["sky"] + u["blue"]) + u["bias"] + noise)          # queries (W_Q = I)
tokens = ["<start>", "a", "red", "ball", "on", "green", "grass"]
r7 = np.random.default_rng(7)
alpha = 4.0
K = np.stack([0.5 * alpha * u["bias"],                         # start token: matches every position a little
              0.3 * r7.standard_normal(d), alpha * u["red"], alpha * u["ball"],
              0.3 * r7.standard_normal(d), alpha * u["green"], alpha * u["grass"]])
logits = H @ K.T / np.sqrt(d) * 3.5
A = np.exp(logits - logits.max(-1, keepdims=True))
A /= A.sum(-1, keepdims=True)                                  # softmax over tokens, per position
print("attention sums per position:", np.allclose(A.sum(-1), 1))
show = [0, 2, 3, 5, 6]
fig, axs = plt.subplots(1, len(show) + 2, figsize=(lm.WIDTHS["wide"], 1.33),
                        gridspec_kw=dict(wspace=0.05, width_ratios=[1] * (len(show) + 1) + [0.07]))
axs[0].imshow(test, interpolation="bilinear"); axs[0].set_title("scene", fontsize=8.5, pad=3)
cm = LinearSegmentedColormap.from_list("a", ["#FFFFFF", "#F3B6CF", lm.ACCENT, "#5C0A2C"])
for ax, j in zip(axs[1:], show):
    im = ax.imshow(A[..., j], cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"\u201c{tokens[j]}\u201d" if j else r"$\langle$start$\rangle$", fontsize=8.5, pad=3)
cb = fig.colorbar(im, cax=axs[-1], ticks=[0, 0.5, 1])
cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=7, length=2)
for ax in axs[:-1]:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.5)
print("mean attention per token:", dict(zip(tokens, np.round(A.mean((0, 1)), 3))))
lm.save(fig, __file__, "ch07_xattn")

# ======================================================= thumbnails for the TikZ pipeline
def thumb(arr, name, cmap=None):
    fig = plt.figure(figsize=(0.6, 0.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(arr, cmap=cmap, interpolation="nearest" if arr.shape[0] <= 64 else "bilinear")
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / f"{name}.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


z0 = Z[..., 0]
zr = np.random.default_rng(12).standard_normal(z0.shape) * z0.std()
thumb(test, "ch07_thumb_img")
thumb(z0, "ch07_thumb_z", "gray")
thumb(np.sqrt(0.5) * z0 + np.sqrt(0.5) * zr, "ch07_thumb_zt", "gray")
thumb(zr, "ch07_thumb_zT", "gray")
print("wrote thumbnails")
