"""Chapter 1: a model simple cell (a Gabor filter) and a model complex cell
(the max over simple cells at nearby positions). Responses are computed from
the model, not measured data.

ch01_simple_complex : (a) receptive field with bar stimuli; (b) orientation
                      tuning; (c) response vs. bar position, simple vs complex.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")
DIV = lm.cmap("diverging")

S = 61
yy, xx = np.mgrid[-(S // 2):S // 2 + 1, -(S // 2):S // 2 + 1].astype(float)


def gabor(theta=0.0, cx=0.0, sigma=5.0, lam=14.0, gamma=0.55):
    """Vertical stripes for theta=0 (responds to vertical bars), centred at
    horizontal offset cx (measured perpendicular to the stripes)."""
    xr = (xx - cx * np.cos(theta)) * np.cos(theta) + (yy - cx * np.sin(theta)) * np.sin(theta)
    yr = -(xx - cx * np.cos(theta)) * np.sin(theta) + (yy - cx * np.sin(theta)) * np.cos(theta)
    g = np.exp(-(xr ** 2 + (gamma * yr) ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * xr / lam)
    return g - g.mean()


def bar(alpha=0.0, p=0.0, width=6.0):
    """Bright bar; alpha = tilt from vertical, p = offset perpendicular to it."""
    d = xx * np.cos(alpha) + yy * np.sin(alpha) - p
    return 1 / (1 + np.exp((np.abs(d) - width / 2) / 0.5))


relu = lambda z: np.maximum(z, 0)


def fig_simple_complex():
    G = gabor()
    angles = np.linspace(-90, 90, 181)
    tuning = np.array([relu(np.sum(G * bar(np.deg2rad(a)))) for a in angles])
    pos = np.linspace(-20, 20, 161)
    simple = np.array([relu(np.sum(G * bar(0, p))) for p in pos])
    pool = [gabor(cx=c) for c in np.arange(-12, 13, 2)]
    complex_ = np.array([max(relu(np.sum(g * bar(0, p))) for g in pool) for p in pos])
    m = simple.max()
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.0),
                            gridspec_kw=dict(width_ratios=[0.8, 1.15, 1.15], wspace=0.38))
    ax = axs[0]
    v = np.abs(G).max()
    c = 10
    ax.imshow(G[c:-c, c:-c], cmap=DIV, vmin=-v, vmax=v, interpolation="bilinear")
    S2 = S - 2 * c
    ax.text(S2 // 2, 2, "ON", ha="center", va="top", color=lm.CORAL, fontsize=7.5,
            weight="bold")
    ax.text(S2 // 2 - 7.5, S2 - 2, "OFF", ha="center", va="bottom", color=lm.BLUE,
            fontsize=7, weight="bold")
    ax.text(S2 // 2 + 7.5, S2 - 2, "OFF", ha="center", va="bottom", color=lm.BLUE,
            fontsize=7, weight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
    ax.set_title("(a) model receptive field", fontsize=8, pad=3)

    ax = axs[1]
    ax.plot(angles, tuning / m, color=lm.ACCENT)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel("bar tilt from vertical (degrees)", fontsize=7.5)
    ax.set_ylabel("response", fontsize=7.5)
    ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1])
    ax.set_title("(b) orientation tuning", fontsize=8, pad=3)
    # tiny bar icons
    for a in [-90, -45, 0, 45, 90]:
        t = np.deg2rad(a)
        x0, y0 = a, 1.17
        dx, dy = 6 * np.sin(t), 0.075 * np.cos(t)
        ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], color=lm.GOLD, lw=2.4,
                solid_capstyle="butt")

    ax = axs[2]
    ax.plot(pos, simple / m, color=lm.ACCENT, label="simple")
    ax.plot(pos, complex_ / m, color=lm.CORAL)
    lm.annotate(ax, "simple\ncell", (-2.4, 0.55), (-9, 0.25), color=lm.ACCENT, ha="center", va="center")
    ax.text(-18, 1.12, "complex cell", color=lm.CORAL, fontsize=7.5)
    ax.set_xlabel("bar position (pixels)", fontsize=7.5)
    ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1])
    ax.set_title("(c) sensitivity to position", fontsize=8, pad=3)
    print("complex/simple at p=8: %.2f / %.2f" % (complex_[pos.searchsorted(8)] / m,
                                                  simple[pos.searchsorted(8)] / m))
    lm.save(fig, __file__, "ch01_simple_complex")


if __name__ == "__main__":
    fig_simple_complex()
