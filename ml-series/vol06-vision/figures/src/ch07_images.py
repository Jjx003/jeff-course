"""Chapter 7: figures built on two small synthetic pictures.

The pictures (a hot-air balloon over hills and a sailing boat at sea) are drawn
from simple shapes with NumPy; no photographs are used. This script writes

ch07_augment : SimCLR-style augmentations; two random views of each picture.
ch07_patches : how a Vision Transformer cuts an image into patch tokens.
ch07_noising : the forward noising process of a diffusion model,
               x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps, linear beta schedule.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.ndimage import map_coordinates, gaussian_filter

lm.setup(accent="AF601A")


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def _grid(S, ss=3):
    """Supersampled pixel-centre coordinates on a 0..1 canvas."""
    n = S * ss
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    return (xx + 0.5) / n, (yy + 0.5) / n


def _down(img, ss=3):
    S = img.shape[0] // ss
    return img.reshape(S, ss, S, ss, 3).mean(axis=(1, 3))


def _paint(img, mask, col, alpha=1.0):
    m = mask[..., None].astype(float) * alpha
    img[:] = img * (1 - m) + m * _hex(col)


def balloon(S=192):
    xx, yy = _grid(S)
    img = np.zeros(xx.shape + (3,))
    t = yy[..., None]
    img[:] = (1 - t) * _hex("#9CC9E6") + t * _hex("#F6E7C8")          # sky
    _paint(img, (xx - 0.80) ** 2 + (yy - 0.20) ** 2 < 0.07 ** 2, "#F9D56E")  # sun
    for cx, cy, r in [(0.18, 0.22, 0.05), (0.25, 0.20, 0.065), (0.32, 0.23, 0.045),
                      (0.60, 0.40, 0.035), (0.655, 0.385, 0.045), (0.71, 0.405, 0.03)]:
        _paint(img, (xx - cx) ** 2 + ((yy - cy) * 1.6) ** 2 < r ** 2, "#FFFFFF", 0.9)
    _paint(img, yy > 0.70 + 0.06 * np.sin(5.5 * xx + 0.6), "#8DBF7A")  # far hill
    _paint(img, yy > 0.80 + 0.05 * np.sin(7.0 * xx + 2.5), "#4E9A5B")  # near hill
    # balloon envelope: a circle on top of a narrowing cone
    cx, cy, R = 0.42, 0.36, 0.17
    env = ((xx - cx) ** 2 + (yy - cy) ** 2 < R ** 2)
    cone = (yy >= cy) & (yy < cy + 0.25) & (np.abs(xx - cx) < R * (1 - (yy - cy) / 0.29))
    env = env | cone
    ang = np.arctan2(xx - cx, 0.35)                                   # stripes
    stripe = np.floor((np.sin(ang) * 1.0 / (np.maximum(1e-3, R)) + 10) * 1.6).astype(int) % 3
    cols = ["#E4572E", "#E1A729", "#AF601A"]
    for k in range(3):
        _paint(img, env & (stripe == k), cols[k])
    # ropes and basket
    by = cy + 0.30
    for x0, x1 in [(cx - 0.055, cx - 0.03), (cx + 0.055, cx + 0.03)]:
        f = (yy > cy + 0.245) & (yy < by)
        xl = x0 + (x1 - x0) * (yy - (cy + 0.245)) / (by - cy - 0.245)
        _paint(img, f & (np.abs(xx - xl) < 0.004), "#5A4632")
    _paint(img, (np.abs(xx - cx) < 0.035) & (yy >= by) & (yy < by + 0.05), "#7B4B2A")
    return np.clip(_down(img), 0, 1)


def boat(S=192):
    xx, yy = _grid(S)
    img = np.zeros(xx.shape + (3,))
    t = yy[..., None]
    img[:] = (1 - t) * _hex("#F3D9B1") + t * _hex("#F7C59F")           # evening sky
    _paint(img, (xx - 0.25) ** 2 + (yy - 0.42) ** 2 < 0.09 ** 2, "#F28F5B")  # low sun
    sea = yy > 0.55
    ts = ((yy - 0.55) / 0.45)[..., None]
    seacol = (1 - ts) * _hex("#5FA8C8") + ts * _hex("#2E6F95")
    img[:] = np.where(sea[..., None], seacol, img)
    for k in range(9):                                                  # wave glints
        wy = 0.60 + 0.045 * k
        _paint(img, (np.abs(yy - wy - 0.008 * np.sin(18 * xx + k)) < 0.004) & sea, "#BFE3F0", 0.6)
    # hull
    hx, hy = 0.58, 0.66
    hull = (yy > hy) & (yy < hy + 0.07) & (np.abs(xx - hx) < 0.24 - 1.2 * (yy - hy))
    _paint(img, hull, "#7768AE")
    _paint(img, (np.abs(xx - hx + 0.01) < 0.008) & (yy > 0.18) & (yy <= hy), "#4A3B2A")  # mast
    # main sail (right triangle left of mast) and jib (right of mast)
    m1 = (xx < hx - 0.015) & (yy > 0.20) & (yy < hy - 0.02) & \
         (xx > hx - 0.015 - 0.30 * (yy - 0.20) / (hy - 0.22))
    _paint(img, m1, "#FBF7EF")
    m2 = (xx > hx + 0.005) & (yy > 0.26) & (yy < hy - 0.03) & \
         (xx < hx + 0.005 + 0.20 * (yy - 0.26) / (hy - 0.29))
    _paint(img, m2, "#E4572E")
    return np.clip(_down(img), 0, 1)


# ------------------------------------------------------------------ augmentation
def augment(img, r, out=96):
    S = img.shape[0]
    # random resized crop: area fraction in [0.25, 1], aspect ratio in [3/4, 4/3]
    area = r.uniform(0.25, 1.0) * S * S
    ar = np.exp(r.uniform(np.log(3 / 4), np.log(4 / 3)))
    w = min(S, np.sqrt(area * ar)); h = min(S, np.sqrt(area / ar))
    x0 = r.uniform(0, S - w); y0 = r.uniform(0, S - h)
    gy, gx = np.mgrid[0:out, 0:out].astype(float)
    sx = x0 + (gx + 0.5) * w / out - 0.5
    sy = y0 + (gy + 0.5) * h / out - 0.5
    crop = np.stack([map_coordinates(img[..., c], [sy, sx], order=1, mode="nearest")
                     for c in range(3)], -1)
    if r.random() < 0.5:                       # horizontal flip
        crop = crop[:, ::-1]
    if r.random() < 0.8:                       # colour jitter
        hsv = rgb_to_hsv(np.clip(crop, 0, 1))
        hsv[..., 0] = (hsv[..., 0] + r.uniform(-0.1, 0.1)) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * r.uniform(0.4, 1.6), 0, 1)
        crop = hsv_to_rgb(hsv)
        crop = crop * r.uniform(0.6, 1.4)
        m = crop.mean()
        crop = (crop - m) * r.uniform(0.6, 1.4) + m
    if r.random() < 0.2:                       # grayscale
        g = crop @ np.array([0.299, 0.587, 0.114])
        crop = np.repeat(g[..., None], 3, -1)
    if r.random() < 0.5:                       # blur
        s = r.uniform(0.5, 2.0)
        crop = np.stack([gaussian_filter(crop[..., c], s) for c in range(3)], -1)
    return np.clip(crop, 0, 1)


def fig_augment():
    pics = [balloon(), boat()]
    FW, FH = lm.WIDTHS["text"], 1.78
    fig = plt.figure(figsize=(FW, FH))
    seeds = [[11, 5, 23, 8], [4, 36, 17, 29]]
    W = 1 / 6.15
    H = W * FW / FH
    for row, (img, sd) in enumerate(zip(pics, seeds)):
        y = 0.88 - H - row * (H + 0.05)
        ax = fig.add_axes([0.0, y, W * 1.0, H])
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#555555"); s.set_linewidth(0.8)
        for k in range(4):
            v = augment(img, np.random.default_rng(sd[k]))
            ax2 = fig.add_axes([W * 1.25 + k * W * 1.2, y, W, H])
            ax2.imshow(v); ax2.set_xticks([]); ax2.set_yticks([])
            for s in ax2.spines.values():
                s.set_visible(True); s.set_color(lm.ACCENT if row == 0 else lm.PURPLE)
                s.set_linewidth(1.0)
    fig.text(W / 2, 0.92, "original", ha="center", fontsize=8.5)
    fig.text(W * 1.25 + 2 * W * 1.2 - 0.1 * W, 0.92,
             "four random views of each original", ha="center", fontsize=8.5)
    lm.save(fig, __file__, "ch07_augment")


# ------------------------------------------------------------------ patches
def fig_patches():
    img = balloon(S=96)
    P = 16; n = 96 // P
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.2))
    # (a) whole image with grid
    ax = fig.add_axes([0.0, 0.13, 0.26, 0.78])
    ax.imshow(img, extent=(0, 96, 96, 0))
    for k in range(1, n):
        ax.axhline(k * P, color="white", lw=0.9); ax.axvline(k * P, color="white", lw=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) cut into patches", fontsize=8, loc="left")
    # (b) exploded patches with raster index
    ax = fig.add_axes([0.30, 0.13, 0.26, 0.78])
    g = 3
    for i in range(n):
        for j in range(n):
            x0 = j * (P + g); y0 = i * (P + g)
            ax.imshow(img[i * P:(i + 1) * P, j * P:(j + 1) * P],
                      extent=(x0, x0 + P, y0 + P, y0))
            ax.text(x0 + 1.0, y0 + 1.0, str(i * n + j + 1), fontsize=7.2, color="#222222",
                    va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(-1, n * (P + g)); ax.set_ylim(n * (P + g), -1)
    ax.axis("off")
    ax.set_title("(b) 36 patches", fontsize=8, loc="left")
    # (c) the sequence: tokens as columns
    ax = fig.add_axes([0.61, 0.13, 0.39, 0.78])
    ax.set_xlim(0, 10.4); ax.set_ylim(-1.6, 7.2); ax.axis("off")
    ax.set_title("(c) a sequence of tokens", fontsize=8, loc="left")
    show = [1, 2, None, 15, 16, None, 35, 36]
    for k, idx in enumerate(show):
        x = 1.3 + k * 1.15
        if idx is None:
            ax.text(x + 0.42, 3.4, r"$\cdots$", ha="center", va="center", fontsize=10)
            continue
        i, j = divmod(idx - 1, n)
        ax.imshow(img[i * P:(i + 1) * P, j * P:(j + 1) * P], extent=(x, x + 0.85, 7.0, 6.15))
        # flattened vector: a tall coloured strip
        patch = img[i * P:(i + 1) * P, j * P:(j + 1) * P].reshape(-1, 3)
        strip = patch[::12][:, None, :]
        ax.imshow(strip, extent=(x + 0.17, x + 0.68, 5.6, 1.2), aspect="auto",
                  interpolation="nearest")
        ax.add_patch(Rectangle((x + 0.17, 1.2), 0.51, 4.4, fc="none", ec="#666666", lw=0.5))
        ax.text(x + 0.42, 0.55, str(idx), ha="center", fontsize=7.3)
    ax.imshow(np.full((1, 1, 3), _hex("#F2D3B3")), extent=(0.05, 0.85, 5.6, 1.2), aspect="auto")
    ax.add_patch(Rectangle((0.05, 1.2), 0.8, 4.4, fc="none", ec=lm.ACCENT, lw=0.9))
    ax.text(0.45, 3.4, "[CLS]", rotation=90, ha="center", va="center", fontsize=7.3,
            color=lm.ACCENT)
    ax.text(0.45, 0.55, "0", ha="center", fontsize=7.3, color=lm.ACCENT)
    ax.text(5.2, -0.6, "position", ha="center", fontsize=7, color="#555555")
    ax.text(5.2, -1.45, "each patch flattened to $16\\cdot16\\cdot3 = 768$ numbers",
            ha="center", fontsize=7, color="#555555")
    lm.save(fig, __file__, "ch07_patches")


# ------------------------------------------------------------------ noising
def fig_noising():
    x0 = balloon(S=128) * 2 - 1                         # pixel values scaled to [-1, 1]
    T = 1000
    beta = np.linspace(1e-4, 0.02, T)                   # DDPM's linear schedule
    abar = np.cumprod(1 - beta)
    eps = np.random.default_rng(0).normal(size=x0.shape)
    ts = [0, 50, 150, 300, 500, 1000]
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.25))
    w = 1 / len(ts)
    for k, t in enumerate(ts):
        a = abar[t - 1] if t > 0 else 1.0
        xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps if t > 0 else x0
        ax = fig.add_axes([k * w + 0.008, 0.2, w - 0.016, 0.72])
        ax.imshow(np.clip((xt + 1) / 2, 0, 1)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        lab = f"$t={t}$"
        ax.text(0.5, -0.1, lab, transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
        ax.text(0.5, 1.03, f"$\\sqrt{{\\bar\\alpha_t}}={np.sqrt(a):.2f}$",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=7.3, color="#555555")
    print("sqrt abar at", [(t, round(float(np.sqrt(abar[t - 1])), 3)) for t in ts[1:]])
    lm.save(fig, __file__, "ch07_noising")


if __name__ == "__main__":
    fig_augment()
    fig_patches()
    fig_noising()
