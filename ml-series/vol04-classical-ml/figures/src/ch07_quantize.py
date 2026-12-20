"""Chapter 7: colour quantisation with k-means.
A procedurally generated landscape (synthetic, not a photograph) is
re-coloured with K = 2, 4, 8, 16 colours: run k-means (k-means++ start) on
the RGB values of the pixels, then paint every pixel with its centre.
Swatches under each panel show the palette (the centres).
Figure: ch07_quantize."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch07_lib as L

lm.setup(accent="A93226")


def landscape(h=150, w=200, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = np.zeros((h, w, 3))
    horizon = 0.56
    # sky: deep blue at top -> rose -> gold at the horizon
    t = np.clip(yy / horizon, 0, 1)[..., None]
    top = np.array([0.13, 0.20, 0.45]); mid = np.array([0.82, 0.42, 0.45]); low = np.array([0.99, 0.80, 0.42])
    sky = np.where(t < 0.6, top + (mid - top) * (t / 0.6), mid + (low - mid) * ((t - 0.6) / 0.4))
    img[:] = sky
    # sun
    d = np.sqrt(((xx - 0.66) * w / h) ** 2 + (yy - 0.47) ** 2)
    sun = np.clip(1 - (d - 0.075) / 0.012, 0, 1)[..., None]
    img = img * (1 - sun) + np.array([1.0, 0.95, 0.75]) * sun
    glow = np.exp(-(d / 0.18) ** 2)[..., None] * 0.25
    img = np.clip(img + glow * np.array([1.0, 0.6, 0.2]), 0, 1)
    # two ranges of hills
    x1 = xx[0]
    far = horizon - 0.10 - 0.05 * np.sin(7 * x1 + 1) - 0.03 * np.sin(17 * x1)
    near = horizon - 0.02 - 0.08 * np.exp(-((x1 - 0.2) / 0.18) ** 2) - 0.03 * np.sin(11 * x1 + 2)
    for ridge, col in ((far, np.array([0.42, 0.30, 0.45])), (near, np.array([0.20, 0.17, 0.28]))):
        m = (yy > ridge[None, :]) & (yy < horizon)
        shade = (1 - 0.25 * (yy - ridge[None, :]) / 0.2)[..., None]
        img[m] = (col * shade)[m]
    # lake: mirrored sky, darkened, with ripples
    below = yy >= horizon
    my = np.clip(2 * horizon - yy, 0, 1)
    iy = np.clip((my * h).astype(int) - 2, 0, h - 1)
    ix = np.clip((xx * w + 3 * np.sin(yy * 120 + rng.normal(0, 0.3, yy.shape))).astype(int), 0, w - 1)
    refl = img[iy, ix] * 0.72 + np.array([0.02, 0.04, 0.10])
    img[below] = refl[below]
    img = np.clip(img + rng.normal(0, 0.012, img.shape), 0, 1)
    return img


def quantise(img, K, rng):
    P = img.reshape(-1, 3)
    sub = P[rng.choice(len(P), 6000, replace=False)]
    best = None
    for _ in range(3):
        C, z, J = L.kmeans(sub, L.kmeanspp_init(sub, K, rng), max_iter=60)
        if best is None or J < best[2]:
            best = (C, z, J)
    C = best[0]
    z = ((P[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    err = np.sqrt(((P - C[z]) ** 2).sum(1).mean())
    return C[z].reshape(img.shape), C, err


def main():
    rng = np.random.default_rng(0)
    img = landscape()
    Ks = [2, 4, 8, 16]
    W, n, gap = lm.WIDTHS["wide"], 5, 0.07
    w = (W - gap * (n - 1)) / n
    hi = w * img.shape[0] / img.shape[1]
    hs, hg, ht = 0.11, 0.04, 0.3
    H = ht + hi + hg + hs
    fig = plt.figure(figsize=(W, H))
    def axes(i, y0, hh):
        return fig.add_axes([(i * (w + gap)) / W, y0 / H, w / W, hh / H])
    ax = axes(0, hs + hg, hi); ax.imshow(img, interpolation="nearest", aspect="auto"); ax.axis("off")
    ax.set_title("original\n(24 bits per pixel)", fontsize=7.5, pad=2, linespacing=1.1)
    for i, K in enumerate(Ks):
        q, C, err = quantise(img, K, rng)
        print(f"K={K}: rms colour error {err:.4f}")
        ax = axes(i + 1, hs + hg, hi); ax.imshow(q, interpolation="nearest", aspect="auto"); ax.axis("off")
        b_ = int(np.log2(K))
        ax.set_title(f"$K = {K}$\n({b_} bit{'s' if b_ > 1 else ''} per pixel)", fontsize=7.5, pad=2, linespacing=1.1)
        sw = axes(i + 1, 0, hs)
        order = np.argsort(C @ np.array([0.3, 0.59, 0.11]))
        sw.imshow(C[order][None], aspect="auto", interpolation="nearest"); sw.axis("off")
    lm.save(fig, __file__, "ch07_quantize")


if __name__ == "__main__":
    main()
