"""Chapter 7: "eigenfaces" on a synthetic face dataset.

No real face photographs are used. A small program draws 64x64 grey-scale
cartoon faces with random lighting direction, brightness, face shape, hairline,
eye position and size, eyebrow height and mouth curvature (seeded NumPy random
numbers). We then run PCA on these images exactly as Sirovich & Kirby and
Turk & Pentland did on photographs.

Produces
  ch07_faces_gallery.pdf  a sample of faces, the mean face, and the first eight
                          eigenfaces (principal directions shown as images)
  ch07_faces_recon.pdf    reconstructing two faces from k = 1, 2, 4, 8, 16, 32
                          components
  ch07_scree.pdf          (a) eigenvalue spectrum, (b) cumulative explained
                          variance with the 90% / 95% / 99% thresholds
  ch07_faces_map.pdf      every face placed at its first two PCA scores,
                          coloured by the hidden lighting parameter
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

lm.setup(accent="1A5276")

S = 64
N = 1500
GREY = LinearSegmentedColormap.from_list("g", ["#14181D", "#F4F1EC"])
DIV = LinearSegmentedColormap.from_list("d", [lm.BLUE, "#F7F7F7", lm.CORAL])


def soft(d, w=0.9):
    """Smooth step: 1 inside (d < 0), 0 outside, anti-aliased over ~w pixels."""
    return 1.0 / (1.0 + np.exp(np.clip(d / w, -40, 40)))


def make_face(p):
    y, x = np.mgrid[0:S, 0:S].astype(float)
    cx, cy = S / 2 - 0.5, S / 2 + 1.0
    # head: ellipse
    ax_, ay_ = p["fw"], p["fh"]
    dhead = (np.sqrt(((x - cx) / ax_) ** 2 + ((y - cy) / ay_) ** 2) - 1) * min(ax_, ay_)
    head = soft(dhead, 1.0)
    img = np.full((S, S), 0.80)                       # background
    skin = p["bright"] * (1 + p["light"] * (x - cx) / 22)   # side lighting
    # gentle rounding of the face (darker towards the rim)
    rim = np.clip(((x - cx) / ax_) ** 2 + ((y - cy) / ay_) ** 2, 0, 1)
    skin = skin * (1 - 0.18 * rim)
    img = img * (1 - head) + skin * head
    # hair: dark cap above the hairline, inside the head
    hair = soft(y - (cy - ay_ + p["hair"]), 1.2) * soft(dhead - 1.5, 1.0)
    img = img * (1 - hair) + p["haircol"] * hair
    # eyes
    ey = cy - p["eyey"]
    for sgn in (-1, 1):
        ex = cx + sgn * p["eyes"]
        de = (np.sqrt(((x - ex) / (p["eyer"] * 1.35)) ** 2 + ((y - ey) / p["eyer"]) ** 2) - 1) * p["eyer"]
        e = soft(de, 0.7)
        img = img * (1 - e) + 0.06 * e
        # eyebrow: short dark bar
        by = ey - p["brow"]
        db = np.maximum(np.abs(x - ex) - 4.2, 0) ** 2 + (y - by - 0.08 * sgn * (x - ex) * p["tilt"]) ** 2
        b = soft(np.sqrt(db) - 0.9, 0.6)
        img = img * (1 - 0.8 * b) + 0.12 * 0.8 * b
    # nose: soft shadow on the side away from the light
    nx = cx - 1.5 * np.sign(p["light"] + 1e-9)
    dn = np.sqrt(((x - nx) / 1.4) ** 2 + ((y - (cy + 3)) / 4.5) ** 2) - 1
    n = soft(dn * 2, 0.8) * min(1, abs(p["light"]) * 2 + 0.25)
    img = img * (1 - 0.25 * n)
    # mouth: arc y = my + curv * (x - cx)^2, |x - cx| < mw
    my = cy + p["mouthy"]
    dm = np.abs(y - (my - p["smile"] * ((x - cx) ** 2 - p["mw"] ** 2 / 3) / p["mw"] ** 2 * 4))
    m = soft(dm - 0.8, 0.5) * soft(np.abs(x - cx) - p["mw"], 0.7)
    img = img * (1 - m) + 0.1 * m
    return np.clip(img, 0, 1)


def sample_params(rng):
    return dict(fw=rng.uniform(17, 23), fh=rng.uniform(23, 27),
                bright=rng.uniform(0.62, 0.92), light=rng.uniform(-0.6, 0.6),
                hair=rng.uniform(5, 12), haircol=rng.uniform(0.05, 0.3),
                eyey=rng.uniform(2.5, 6.5), eyes=rng.uniform(6.5, 9.0),
                eyer=rng.uniform(1.6, 2.6), brow=rng.uniform(3.5, 6.0),
                tilt=rng.uniform(-1, 1), mouthy=rng.uniform(9, 13),
                smile=rng.uniform(-1.5, 3.0), mw=rng.uniform(4.5, 7.5))


def pick_examples(P):
    """Choose a varied handful of faces to display (smiles, frowns, both lightings)."""
    sm = np.array([p["smile"] for p in P]); li = np.array([p["light"] for p in P])
    want = [(2.5, -0.5), (-1.2, 0.4), (1.0, 0.0), (2.8, 0.5), (-0.5, -0.3),
            (1.8, 0.3), (0.2, -0.55), (2.2, -0.1), (-1.0, 0.1)]
    out = []
    for s_, l_ in want:
        d = (sm - s_) ** 2 / 4 + (li - l_) ** 2
        d[out] = np.inf
        out.append(int(np.argmin(d)))
    return out


def dataset():
    rng = np.random.default_rng(1901)
    P = [sample_params(rng) for _ in range(N)]
    X = np.stack([make_face(p).ravel() for p in P])
    return X, P


def pca(X):
    mean = X.mean(axis=0)
    Xc = X - mean
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = s ** 2 / len(X)
    return mean, Vt, lam, Xc @ Vt.T


def show(ax, v, cmap=GREY, norm=None, vmin=0, vmax=1):
    if norm is None:
        ax.imshow(v.reshape(S, S), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="lanczos")
    else:
        ax.imshow(v.reshape(S, S), cmap=cmap, norm=norm, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_gallery(X, mean, Vt, lam):
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.2))
    # top row: 9 sample faces;  bottom row: mean + 8 eigenfaces
    gs = fig.add_gridspec(2, 9, left=0.005, right=0.995, top=0.90, bottom=0.01,
                          wspace=0.07, hspace=0.5)
    for j, i in enumerate(SHOWN):
        ax = fig.add_subplot(gs[0, j]); show(ax, X[i])
    fig.text(0.005, 0.945, "(a) nine of the 1,500 synthetic faces (each is a point in $\\mathbb{R}^{4096}$)",
             fontsize=8.5, ha="left")
    ax = fig.add_subplot(gs[1, 0]); show(ax, mean)
    ax.set_title("mean", fontsize=8, pad=2)
    tot = lam.sum()
    for j in range(8):
        ax = fig.add_subplot(gs[1, j + 1])
        v = Vt[j] * np.sign(Vt[j].sum() + 1e-12)
        a = np.abs(v).max()
        show(ax, v, cmap=DIV, norm=TwoSlopeNorm(0, -a, a))
        ax.set_title(f"$\\mathbf{{q}}_{{{j+1}}}$  {100*lam[j]/tot:.0f}%", fontsize=8, pad=2)
    fig.text(0.005, 0.47, "(b) the mean face and the first eight eigenfaces, with the share of variance each captures",
             fontsize=8.5, ha="left")
    lm.save(fig, __file__, "ch07_faces_gallery")


def fig_recon(X, mean, Vt, lam, Z):
    ks = [1, 2, 4, 8, 16, 32]
    idx = RECON
    nc = len(ks) + 1
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.3))
    gs = fig.add_gridspec(2, nc + 1, left=0.005, right=0.995, top=0.84, bottom=0.01,
                          wspace=0.07, hspace=0.08, width_ratios=[1] * (nc - 1) + [0.25, 1])
    tot = lam.sum()
    for r, i in enumerate(idx):
        for c, k in enumerate(ks):
            ax = fig.add_subplot(gs[r, c])
            show(ax, mean + Z[i, :k] @ Vt[:k])
            if r == 0:
                ax.set_title(f"$k={k}$\n{100*lam[:k].sum()/tot:.0f}% of variance", fontsize=7.5, pad=3)
        ax = fig.add_subplot(gs[r, nc])
        show(ax, X[i])
        if r == 0:
            ax.set_title("original\n(all 4096)", fontsize=7.5, pad=3)
    lm.save(fig, __file__, "ch07_faces_recon")


def fig_scree(lam):
    tot = lam.sum()
    frac = lam / tot
    cum = np.cumsum(frac)
    K = 40
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35))
    plt.subplots_adjust(left=0.08, right=0.985, bottom=0.19, top=0.9, wspace=0.32)
    ax = axes[0]
    ks = np.arange(1, K + 1)
    ax.bar(ks, 100 * frac[:K], color=lm.ACCENT, width=0.72, lw=0)
    ax.set_xlabel("component $i$")
    ax.set_ylabel("variance captured (%)")
    ax.set_xlim(0.3, K + 0.7)
    ax.set_title("(a) each eigenvalue as a share of the total", fontsize=8.5, loc="left")
    ax = axes[1]
    K = 52
    kk = np.arange(0, K + 1)
    cc = np.concatenate([[0], cum[:K]])
    ax.plot(kk, 100 * cc, color=lm.ACCENT, lw=1.8, marker="o", ms=2.6)
    for thr, col in ((0.90, lm.GREEN), (0.95, lm.GOLD), (0.99, lm.CORAL)):
        k = int(np.searchsorted(cum, thr) + 1)
        ax.axhline(100 * thr, color=col, lw=0.8, ls=(0, (3, 2)))
        ax.plot([k, k], [0, 100 * cum[k - 1]], color=col, lw=0.8, ls=(0, (3, 2)))
        yl = {0.90: 42, 0.95: 30, 0.99: 18}[thr]
        ax.text(K + 0.5, yl, f"{int(100*thr)}% of the variance needs $k={k}$", color=col,
                fontsize=7.5, ha="right", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_xlim(0, K + 0.7)
    ax.set_ylim(0, 102)
    ax.set_xlabel("number of components kept, $k$")
    ax.set_ylabel("cumulative variance (%)")
    ax.set_title("(b) cumulative share, with three common thresholds", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch07_scree")


def fig_map(X, P, Z):
    light = np.array([p["light"] for p in P])
    bright = np.array([p["bright"] for p in P])
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.9))
    plt.subplots_adjust(left=0.07, right=0.99, bottom=0.14, top=0.91, wspace=0.25)
    for ax in axes:
        ax.set_ylim(Z[:, 1].min() - 1.4, Z[:, 1].max() + 2.2)
    LCM = LinearSegmentedColormap.from_list("l", [lm.BLUE, "#D9D9D9", lm.GOLD])
    SCM = LinearSegmentedColormap.from_list("s", ["#2B2B2B", "#D9D9D9", lm.GREEN])
    for ax, val, cm, ttl in ((axes[0], light, LCM, "(a) colour = lighting direction"),
                             (axes[1], bright, SCM, "(b) colour = overall skin brightness")):
        ax.scatter(Z[:, 0], Z[:, 1], c=val, cmap=cm, s=4, lw=0, alpha=0.85)
        ax.set_xlabel("score on $\\mathbf{q}_1$")
        ax.set_title(ttl, fontsize=8.5, loc="left")
        ax.axhline(0, color=lm.GRAY, lw=0.5, zorder=0); ax.axvline(0, color=lm.GRAY, lw=0.5, zorder=0)
    axes[0].set_ylabel("score on $\\mathbf{q}_2$")
    # thumbnails on panel (a)
    pick = [int(np.argmin(Z[:, 0])), int(np.argmax(Z[:, 0])), int(np.argmin(Z[:, 1])), int(np.argmax(Z[:, 1]))]
    for i in pick:
        im = OffsetImage(X[i].reshape(S, S), cmap=GREY, zoom=0.42, norm=plt.Normalize(0, 1))
        ab = AnnotationBbox(im, (Z[i, 0], Z[i, 1]), frameon=True, pad=0.1,
                            bboxprops=dict(edgecolor=lm.GRAY, lw=0.5))
        axes[0].add_artist(ab)
    lm.save(fig, __file__, "ch07_faces_map")


if __name__ == "__main__":
    X, P = dataset()
    SHOWN = pick_examples(P)
    RECON = [SHOWN[0], SHOWN[1]]
    mean, Vt, lam, Z = pca(X)
    # fix signs so that eigenfaces have positive total weight (cosmetic)
    sg = np.sign(Vt.sum(axis=1) + 1e-12)
    Vt = Vt * sg[:, None]; Z = Z * sg[None, :]
    print("top fractions:", np.round(lam[:10] / lam.sum(), 3))
    fig_gallery(X, mean, Vt, lam)
    fig_recon(X, mean, Vt, lam, Z)
    fig_scree(lam)
    fig_map(X, P, Z)
