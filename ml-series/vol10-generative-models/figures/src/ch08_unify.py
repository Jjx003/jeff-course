"""Chapter 8: three ways to corrupt an image, and diffusion as coarse-to-fine.

ch08_corrupt  : a synthetic 32x32 landscape corrupted three ways, left to
                right: Gaussian noise on the DDPM path (abar = 1 ... 0),
                masking pixels in reverse reading order, last pixel first
                (undone in reading order, as an autoregressive model generates), masking pixels in
                a random order (absorbing-state / masked diffusion).
ch08_spectral : a synthetic 128x128 greyscale image with a 1/f amplitude
                spectrum (power ~ 1/f^2, like natural photographs), scaled
                to unit variance per pixel. (a) its radially averaged power
                spectrum, times abar, against the flat spectrum of the added
                noise, (1 - abar), at three noise levels; (b) top: x_t at
                those levels; bottom: the clean image low-pass filtered at
                the frequency where signal and noise power cross.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import lmstyle as lm

lm.setup(accent="C2185B")


# ================================================================ ch08_corrupt
def landscape(n=32):
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    img = np.zeros((n, n, 3))
    sky_top, sky_low = np.array([0.30, 0.52, 0.85]), np.array([0.80, 0.88, 0.97])
    img[:] = sky_top + (sky_low - sky_top) * y[..., None]
    sun = (x - 0.72) ** 2 + (y - 0.25) ** 2 < 0.11 ** 2
    img[sun] = [1.0, 0.82, 0.25]
    hill1 = y > 0.62 + 0.10 * np.sin(5.5 * x + 0.3)
    hill2 = y > 0.75 + 0.06 * np.cos(7 * x + 1.0)
    img[hill1] = [0.36, 0.62, 0.30]
    img[hill2] = [0.22, 0.46, 0.20]
    trunk = (np.abs(x - 0.25) < 0.025) & (y > 0.52) & (y < 0.72)
    crown = (x - 0.25) ** 2 + (y - 0.47) ** 2 < 0.09 ** 2
    img[trunk] = [0.45, 0.30, 0.18]
    img[crown] = [0.15, 0.40, 0.18]
    return img


img = landscape()
n = img.shape[0]
rng = np.random.default_rng(0)
eps = rng.standard_normal(img.shape)
perm = rng.permutation(n * n)
fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
abars = [1.0, 0.97, 0.85, 0.6, 0.3, 0.0]
MASK = np.array([0.80, 0.80, 0.82])

rows = []
x0 = 2 * img - 1
rows.append([np.clip((np.sqrt(a) * x0 + np.sqrt(1 - a) * eps + 1) / 2, 0, 1) for a in abars])
r2, r3 = [], []
for f in fracs:
    k = int(round(f * n * n))
    a = img.reshape(-1, 3).copy(); a[n * n - k:] = MASK; r2.append(a.reshape(n, n, 3))
    b = img.reshape(-1, 3).copy(); b[perm[:k]] = MASK; r3.append(b.reshape(n, n, 3))
rows += [r2, r3]
labels = ["add Gaussian noise\n(diffusion)", "hide pixels, last one first\n(autoregressive)",
          "hide pixels in random order\n(masked diffusion)"]
fig, axs = plt.subplots(3, 6, figsize=(lm.WIDTHS["wide"], 2.75),
                        gridspec_kw=dict(wspace=0.06, hspace=0.1, left=0.25, right=0.99, top=0.89, bottom=0.12))
for r in range(3):
    for c in range(6):
        ax = axs[r, c]
        ax.imshow(rows[r][c], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.5)
    axs[r, 0].text(-0.12, 0.5, labels[r], transform=axs[r, 0].transAxes, ha="right", va="center",
                   fontsize=7.5, linespacing=1.25)
for c in range(6):
    axs[0, c].set_title(fr"$\bar\alpha = {abars[c]:g}$", fontsize=7, pad=2)
    axs[2, c].set_xlabel(f"{int(fracs[c] * 100)}% hidden", fontsize=7, labelpad=2)
fig.text(0.62, 0.965, r"corrupt $\longrightarrow$", ha="center", fontsize=8.5, color=lm.GRAY)
fig.text(0.62, 0.005, r"$\longleftarrow$ generate", ha="center", fontsize=8.5, color=lm.ACCENT)
lm.save(fig, __file__, "ch08_corrupt")


# ================================================================ ch08_spectral
N = 128
rng = np.random.default_rng(3)
fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.fftfreq(N)[None, :]
fr = np.sqrt(fx ** 2 + fy ** 2)
amp = np.where(fr > 0, 1.0 / np.maximum(fr, 1e-9), 0.0)
field = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amp))
field = (field - field.mean()) / field.std()


def radial_power(z):
    P = np.abs(np.fft.fft2(z)) ** 2 / z.size     # white noise of variance 1 -> flat at 1
    bins = np.linspace(0, 0.5, 33)
    idx = np.digitize(fr.ravel(), bins)
    cen = 0.5 * (bins[1:] + bins[:-1])
    pw = np.array([P.ravel()[idx == i].mean() for i in range(1, len(bins))])
    return cen, pw


def lowpass(z, fc):
    return np.real(np.fft.ifft2(np.fft.fft2(z) * (fr <= fc)))


cen, pw = radial_power(field)
levels = [0.5, 0.1, 0.01]              # abar
cols = [lm.GOLD, lm.PURPLE, lm.ACCENT]
fcs = []
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
gs = fig.add_gridspec(2, 4, width_ratios=[2.3, 1, 1, 1], wspace=0.08, hspace=0.08)
ax = fig.add_subplot(gs[:, 0])
ax.axhspan(1e-3, 1, color="#eeeeee", lw=0, zorder=0)
ax.axhline(1, color="#888888", lw=0.8, ls="--", zorder=1)
for a, col in zip(levels, cols):
    snr = a / (1 - a) * pw
    ax.loglog(cen, snr, color=col, lw=1.5, zorder=2)
    cross = cen[np.argmax(snr < 1)]
    fcs.append(cross)
    ax.plot([cross], [1], "o", color=col, ms=3.8, zorder=3)
    ax.text(0.5, {0.5: 1800, 0.1: 600, 0.01: 200}[a], fr"$\bar\alpha={a:g}$", color=col, fontsize=7.5, ha="right", va="center")
    print(f"abar {a}: signal drops below noise at f = {cross:.3f} cycles/pixel")
ax.set_xlabel("spatial frequency (cycles per pixel)", fontsize=8)
ax.set_ylabel("signal-to-noise ratio", fontsize=8)
ax.set_xlim(cen[0] * 0.9, 0.52); ax.set_ylim(2e-3, 6e3)
ax.text(cen[0], 4e-3, "drowned by noise", fontsize=7.5, color="#666666", ha="left", va="bottom")
ax.text(0.5, 1.3, "visible", fontsize=7.5, color="#666666", ha="right", va="bottom")
ax.set_title("(a) which frequencies survive?", fontsize=8, loc="left", pad=3)
for j, (a, fc, col) in enumerate(zip(levels, fcs, cols)):
    xt = np.sqrt(a) * field + np.sqrt(1 - a) * np.random.default_rng(7).standard_normal((N, N))
    for r, (im, lab) in enumerate([(xt, fr"$\bar\alpha={a:g}$"), (lowpass(field, fc), f"clean, $f\\leq{fc:.2f}$")]):
        bx = fig.add_subplot(gs[r, j + 1])
        v = 2.6 * im.std()
        bx.imshow(im, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
        bx.set_xticks([]); bx.set_yticks([])
        for s in bx.spines.values():
            s.set_visible(True); s.set_color(col); s.set_linewidth(1.1)
        if r == 0:
            bx.set_title(lab, fontsize=7.5, pad=2, color=col)
        else:
            bx.set_xlabel(lab, fontsize=7, labelpad=2)
lm.save(fig, __file__, "ch08_spectral")
