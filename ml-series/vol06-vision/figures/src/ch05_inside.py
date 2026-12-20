"""Chapter 5: looking inside the toy-world classifier.

Trains the chapter's TinyCNN on the synthetic four-shape world (see
ch05_toynet.py; nothing here uses real photographs or a pretrained network) and
then applies the chapter's tools to it.  Outputs:

  ch05_world.pdf      sample images from the toy world
  ch05_layers.pdf     layer-1 filters and the image patches that most excite
                      units in layers 2 and 3 (Zeiler-Fergus style)
  ch05_occlusion.pdf  occlusion sensitivity maps
  ch05_saliency.pdf   gradient saliency vs SmoothGrad
  ch05_cam.pdf        class activation maps
  ch05_featviz.pdf    feature visualisation by gradient ascent, without and with
                      regularisation
  ch05_dream.pdf      "deep dream" on layer 3: amplify whatever the layer sees
  ch05_fgsm.pdf       an adversarial example and accuracy-vs-epsilon curves
"""
import os, sys, pathlib
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # small matrices: extra BLAS threads only add overhead
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
sys.path.insert(0, str(HERE))
import numpy as np
import ch05_toynet as T
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

lm.setup(accent="AF601A")
ACC = lm.ACCENT
HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", "#F6D7A7", lm.GOLD, ACC, "#4A1F05"])
DIV = lm.cmap("diverging")
NAMES = T.SHAPES

net, (Xtr, ytr, Xte, yte), acc = T.main_model()
print(f"test accuracy {acc:.3f}")
zte = net.predict(Xte)
pte = T.softmax(zte)
print("median correct-class logit per class:",
      [round(float(np.median(zte[yte == c, c])), 1) for c in range(4)])


def gimg(ax, img, title=None, **kw):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2.5, **kw)


def frame(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)


def heatmap(ax, img, heat, vmax=None, title=None, interp="nearest"):
    """A non-negative map on the HEAT scale, with the object's outline drawn over it."""
    h = np.clip(heat / (vmax if vmax else np.nanmax(heat) + 1e-12), 0, 1)
    im = ax.imshow(h, cmap=HEAT, vmin=0, vmax=1, interpolation=interp)
    ax.contour(img, levels=[0.6], colors=["#555555"], linewidths=0.4, alpha=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2.5)
    return im


# pick tidy examples: one of each class, correctly and confidently classified
def pick(cls, k=0, src=(Xte, yte, pte)):
    X, y, p = src
    idx = np.where((y == cls) & (p[np.arange(len(y)), y] > 0.97))[0]
    return idx[k]


# ===================================================================== world
fig, axs = plt.subplots(2, 8, figsize=(lm.WIDTHS["text"], 1.42))
order = [i for c in range(4) for i in np.where(yte == c)[0][:4]]
for a, i in zip(axs.T.flat, order):
    gimg(a, Xte[i, 0], NAMES[yte[i]])
fig.subplots_adjust(wspace=0.08, hspace=0.32)
lm.save(fig, __file__, "ch05_world")

# ===================================================================== layers
net.forward(Xte)
A2, A3 = net.acts(2), net.acts(3)     # (N,16,16,16), (N,32,8,8)
BG = 0.2


def crop(n, r0, c0, size):
    P = 24
    xp = np.pad(Xte[n, 0], P, constant_values=BG)
    return xp[r0 + P:r0 + P + size, c0 + P:c0 + P + size]


def top_patches(A, u, k, rf, jump, off):
    a = A[:, u]
    flat = a.reshape(len(a), -1)
    best = flat.max(1)
    out, used = [], set()
    for n in np.argsort(-best):
        if len(out) == k:
            break
        i, j = divmod(flat[n].argmax(), a.shape[-1])
        out.append(crop(n, jump * i + off, jump * j + off, rf))
    return out


def selectivity(A):
    """For each unit: fraction of its summed peak response that comes from its favourite class."""
    peak = A.reshape(A.shape[0], A.shape[1], -1).max(-1)        # N, U
    per = np.stack([peak[yte == c].mean(0) for c in range(4)])   # 4, U
    return per.argmax(0), per.max(0) / (per.sum(0) + 1e-12), peak.mean(0)


fav2, sel2, m2 = selectivity(A2)
alive2 = np.where(m2 > 0.05)[0]
# layer 2: four live units with the least class selectivity (generic parts)
u2 = alive2[np.argsort(sel2[alive2])][:4]


def purity(A, u, top=20):
    """Class make-up of the `top` test images that excite unit u most."""
    peak = A[:, u].reshape(len(A), -1).max(1)
    best = np.argsort(-peak)[:top]
    return np.bincount(yte[best], minlength=4) / top


P3 = np.array([purity(A3, u) for u in range(A3.shape[1])])     # (32, 4)
u3 = [int(np.argmax(P3[:, c])) for c in range(4)]
print("layer2 units", u2, "layer3 units", u3, "purities", [P3[u, c] for c, u in enumerate(u3)])

K = 5
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
gs = fig.add_gridspec(4, 1 + 2 * (K + 1) - 1, width_ratios=[1.25] + ([1] * K + [0.35]) + [1] * K,
                      wspace=0.07, hspace=0.12, left=0.0, right=1.0)
# layer 1 filters in a 4x2 block at the left
W1 = net.p["W1"][:, 0]
sub = gs[:, 0].subgridspec(4, 2, wspace=0.12, hspace=0.12)
for f in range(8):
    a = fig.add_subplot(sub[f // 2, f % 2])
    v = np.abs(W1[f]).max()
    a.imshow(W1[f], cmap=DIV, vmin=-v, vmax=v, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.5)
    if f == 0:
        a.set_title("(a) layer 1", fontsize=7.5, loc="left", pad=3)
for r, u in enumerate(u2):
    for k, p in enumerate(top_patches(A2, u, K, 10, 2, -4)):
        a = fig.add_subplot(gs[r, 1 + k]); gimg(a, p)
        if r == 0 and k == 0:
            a.set_title("(b) layer 2: top patches ($10\\times10$)", fontsize=7.5, loc="left", pad=3)
for r, u in enumerate(u3):
    for k, p in enumerate(top_patches(A3, u, K, 20, 4, -8)):
        a = fig.add_subplot(gs[r, 1 + K + 1 + k]); gimg(a, p)
        if r == 0 and k == 0:
            a.set_title("(c) layer 3: top patches ($20\\times20$)", fontsize=7.5, loc="left", pad=3)
lm.save(fig, __file__, "ch05_layers")

# ===================================================================== occlusion
def occlusion_map(x, cls, size=6, fill=BG):
    H = 32 - size + 1
    batch = np.repeat(x[None], H * H, 0).copy()
    for i in range(H):
        for j in range(H):
            batch[i * H + j, 0, i:i + size, j:j + size] = fill
    p = T.softmax(net.predict(batch))[:, cls].reshape(H, H)
    full = np.full((32, 32), np.nan)
    o = size // 2
    full[o:o + H, o:o + H] = p          # value at the occluder's centre pixel
    return full


cands = [pick(c, k) for c in range(4) for k in range(6)]
maps = {n: occlusion_map(Xte[n], yte[n]) for n in cands}
best = {}
for n in cands:                       # per class, the example most hurt by occlusion
    c = yte[n]
    if c not in best or np.nanmin(maps[n]) < np.nanmin(maps[best[c]]):
        best[c] = n
ex = [best[0], best[2], best[3]]
fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["text"] * 0.62, 2.05),
                        gridspec_kw=dict(wspace=0.08, hspace=0.22))
for k, n in enumerate(ex):
    x = Xte[n]; m = maps[n]
    print("occlusion min p", NAMES[yte[n]], round(float(np.nanmin(m)), 4))
    i0, j0 = np.unravel_index(np.nanargmin(m), m.shape)       # most damaging occluder centre
    i0, j0 = i0 - 3, j0 - 3
    xo = x[0].copy(); xo[i0:i0 + 6, j0:j0 + 6] = BG
    a = axs[0, k]; gimg(a, xo, NAMES[yte[n]])
    a.add_patch(Rectangle((j0 - 0.5, i0 - 0.5), 6, 6, fill=False, ec=lm.BLUE, lw=0.9, ls="--"))
    im = heatmap(axs[1, k], x[0], 1 - np.nan_to_num(m, nan=1.0), vmax=1.0)
axs[0, 0].set_ylabel("occluded", fontsize=7.5)
axs[1, 0].set_ylabel("drop in $p$(true)", fontsize=7.5)
cb = fig.colorbar(im, ax=axs[1, :], fraction=0.04, pad=0.03, ticks=[0, 0.5, 1])
cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.4)
lm.save(fig, __file__, "ch05_occlusion")

# ===================================================================== saliency
ex = [pick(1, 0), pick(0, 1), pick(2, 0), pick(3, 0)]
rng = np.random.default_rng(0)
fig, axs = plt.subplots(3, 4, figsize=(lm.WIDTHS["text"] * 0.78, 2.75))
for k, n in enumerate(ex):
    x = Xte[n:n + 1]; c = yte[n]
    g, _ = net.input_grad(x, c)
    sal = np.abs(g[0, 0])
    xs = np.repeat(x, 100, 0) + rng.normal(0, 0.15, (100, 1, 32, 32))
    gg, _ = net.input_grad(xs, np.full(100, c))
    sg = np.abs(gg[:, 0]).mean(0)
    gimg(axs[0, k], x[0, 0], NAMES[c])
    for r, m in [(1, sal), (2, sg)]:
        heatmap(axs[r, k], x[0, 0], m, vmax=np.percentile(m, 99))
for r, t in enumerate(["image", "gradient", "SmoothGrad"]):
    axs[r, 0].set_ylabel(t, fontsize=7.5)
fig.subplots_adjust(wspace=0.06, hspace=0.12)
lm.save(fig, __file__, "ch05_saliency")

# ===================================================================== CAM
fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.2))
gs = fig.add_gridspec(2, 5, wspace=0.08, hspace=0.32)
n = pick(2, 2)
x = Xte[n:n + 1]
c8 = T.cam(net, x, yte[n])[0]
up = T.upsample(c8)
a = fig.add_subplot(gs[0, 0]); gimg(a, x[0, 0], "(a) image")
a = fig.add_subplot(gs[0, 1])
v = np.abs(c8).max()
a.imshow(c8, cmap=DIV, vmin=-v, vmax=v, interpolation="nearest")
frame(a); a.set_title("(b) CAM, $8\\times8$", fontsize=7.5, pad=2.5)
a = fig.add_subplot(gs[0, 2]); heatmap(a, x[0, 0], np.maximum(up, 0), title="(c) upsampled", interp="bilinear")
for k, (cl, kk) in enumerate([(0, 4), (3, 3)]):
    m = pick(cl, kk)
    a = fig.add_subplot(gs[0, 3 + k])
    hm = np.maximum(T.upsample(T.cam(net, Xte[m:m + 1], cl)[0]), 0)
    heatmap(a, Xte[m, 0], hm, title=f"(d) {NAMES[cl]}" if k == 0 else f"(e) {NAMES[cl]}", interp="bilinear")
# a two-object scene the network never saw in training
rng = np.random.default_rng(2)
img = np.full((32, 32), 0.2)
for kind, cx, cy in [("cross", 9.5, 10.0), ("triangle", 22.0, 22.0)]:
    mk = T.shape_mask(kind, cx, cy, rng.uniform(5.5, 7), rng.uniform(0, 6.28))
    img = img * (1 - mk) + 0.9 * mk
img = np.clip(img + rng.normal(0, 0.07, img.shape), 0, 1)
x2 = img[None, None]
pr2 = T.softmax(net.forward(x2))[0]
print("two-object probabilities", dict(zip(NAMES, np.round(pr2, 3))))
cams = np.stack([T.upsample(T.cam(net, x2, c)[0]) for c in range(4)])
a = fig.add_subplot(gs[1, 0]); gimg(a, img, "(f) two objects")
for c in range(4):
    a = fig.add_subplot(gs[1, 1 + c])
    v = np.abs(cams[c]).max()
    a.imshow(cams[c], cmap=DIV, vmin=-v, vmax=v, interpolation="nearest")
    a.contour(img, levels=[0.6], colors=["#444444"], linewidths=0.4, alpha=0.7)
    frame(a)
    a.set_title(f"CAM: {NAMES[c]}", fontsize=7.5, pad=2.5)
lm.save(fig, __file__, "ch05_cam")

# ===================================================================== feature visualisation
def featviz(cls, reg, steps=500, step=0.02, seed=0, sig=0.5, every=2, jit=2, base=0.2, decay=0.02):
    rng = np.random.default_rng(seed)
    x = base + 0.05 * rng.normal(size=(1, 1, 32, 32))
    for t in range(steps):
        if reg:
            dx, dy = rng.integers(-jit, jit + 1, 2); x = np.roll(x, (dx, dy), (2, 3))
        g, _ = net.input_grad(x, cls)
        x = x + step * g / (np.sqrt((g ** 2).mean()) + 1e-12)
        if reg:
            x = np.roll(x, (-dx, -dy), (2, 3))
            if t % every == 0:
                x[0, 0] = gaussian_filter(x[0, 0], sig, mode="wrap")
            x = x - decay * (x - base)          # gentle pull back towards plain grey
        x = np.clip(x, 0, 1)
    z = net.forward(x)[0]
    return x[0, 0], z


fig, axs = plt.subplots(3, 4, figsize=(lm.WIDTHS["text"] * 0.8, 2.95))
for c in range(4):
    n = pick(c, 0)
    gimg(axs[0, c], Xte[n, 0], f"{NAMES[c]}: {zte[n, c]:.0f}")
    for r, reg in [(1, False), (2, True)]:
        im, z = featviz(c, reg)
        gimg(axs[r, c], im, f"{NAMES[c]}: {z[c]:.0f}")
        print("featviz", NAMES[c], "reg" if reg else "raw", "logit", round(z[c], 1),
              "p", round(float(T.softmax(z[None])[0, c]), 4))
for r, t in enumerate(["real image", "plain ascent", "regularised"]):
    axs[r, 0].set_ylabel(t, fontsize=7.5)
fig.subplots_adjust(wspace=0.06, hspace=0.3)
lm.save(fig, __file__, "ch05_featviz")

# ===================================================================== deep dream
def dream_grad(x):
    """Gradient of (1/2)*||h3||^2 (the squared activations of layer 3, summed) w.r.t. x."""
    net.forward(x)
    _, a1, c1, h1, q1, i1, a2, c2, h2, q2, i2, a3, c3, h3, g = net.cache
    p = net.p
    # d(h^2/2)/dh3 = h3, and h3 * relu'(a3) = h3
    dq2, _, _ = T.conv_back(h3, c3, p["W3"], 1, True)
    da2 = T.pool_back(dq2, i2, h2.shape) * (a2 > 0)
    dq1, _, _ = T.conv_back(da2, c2, p["W2"], 1, True)
    da1 = T.pool_back(dq1, i1, h1.shape) * (a1 > 0)
    dx, _, _ = T.conv_back(da1, c1, p["W1"], 2, True)
    return dx.transpose(1, 0, 2, 3).astype(np.float64)


def dream(x0, steps, show, step=0.005, seed=0, jit=2, sig=0.4):
    rng = np.random.default_rng(seed)
    x, out = x0.copy(), {0: x0[0, 0].copy()}
    for t in range(1, steps + 1):
        dx, dy = rng.integers(-jit, jit + 1, 2); x = np.roll(x, (dx, dy), (2, 3))
        g = dream_grad(x)
        x = x + step * g / (np.abs(g).mean() + 1e-12)
        x = np.roll(x, (-dx, -dy), (2, 3))
        x[0, 0] = gaussian_filter(x[0, 0], sig)
        x = np.clip(x, 0, 1)
        if t in show:
            out[t] = x[0, 0].copy()
    return out


show = [10, 20, 40, 80, 160]
n = np.where(yte == 1)[0][0]
rng = np.random.default_rng(5)
starts = [("from a photo", Xte[n:n + 1]),
          ("from noise", np.clip(0.2 + 0.08 * rng.normal(size=(1, 1, 32, 32)), 0, 1))]
fig, axs = plt.subplots(2, 6, figsize=(lm.WIDTHS["text"], 1.72))
for r, (lab, x0) in enumerate(starts):
    o = dream(x0, max(show), show)
    net.forward(x0); e0 = 0.5 * (net.acts(3).astype(float) ** 2).sum()
    for k, t in enumerate([0] + show):
        gimg(axs[r, k], o[t], ("start" if t == 0 else f"step {t}") if r == 0 else None)
    axs[r, 0].set_ylabel(lab, fontsize=7.5)
    net.forward(o[max(show)][None, None]); e1 = 0.5 * (net.acts(3).astype(float) ** 2).sum()
    print(f"dream {lab}: (1/2)||h3||^2 from {e0:.0f} to {e1:.0f}")
fig.subplots_adjust(wspace=0.06, hspace=0.1)
lm.save(fig, __file__, "ch05_dream")

# ===================================================================== FGSM
N = 300
X, y = Xte[:N], yte[:N]
g, pr = net.loss_grad_input(X, y)
rng = np.random.default_rng(1)
signs = rng.choice([-1.0, 1.0], X.shape)
eps_grid = np.linspace(0, 0.12, 13)
acc_f, acc_r, acc_p = [], [], []
for e in eps_grid:
    acc_f.append((net.predict(np.clip(X + e * np.sign(g), 0, 1)).argmax(1) == y).mean())
    acc_r.append((net.predict(np.clip(X + e * signs, 0, 1)).argmax(1) == y).mean())
    xa = X.copy()
    for it in range(7):
        gg, _ = net.loss_grad_input(xa, y)
        xa = np.clip(np.clip(xa + e / 3 * np.sign(gg), X - e, X + e), 0, 1)
    acc_p.append((net.predict(xa).argmax(1) == y).mean())
for e, f, r, p in zip(eps_grid, acc_f, acc_r, acc_p):
    if round(e, 3) in (0.01, 0.02, 0.03, 0.05, 0.1):
        print(f"eps {e:.3f}: FGSM {f:.3f}  PGD {p:.3f}  random {r:.3f}")

# one example for the picture
n = pick(0, 0)
x = Xte[n:n + 1]; c = yte[n]
gx, p0 = net.loss_grad_input(x, np.array([c]))
eps = 0.03
xa = np.clip(x + eps * np.sign(gx), 0, 1)
pa = T.softmax(net.forward(xa))[0]
print("example clean probs", np.round(p0[0], 4), "adv probs", np.round(pa, 4))

W, H = lm.WIDTHS["wide"], 1.85
fig = plt.figure(figsize=(W, H))
sz = 0.92                                         # image panel size in inches
def axin(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])
y0 = 0.5
a = axin(0.0, y0, sz, sz); gimg(a, x[0, 0], "clean image $\\mathbf{x}$")
a = axin(1.42, y0, sz, sz)
a.imshow(np.sign(gx[0, 0]), cmap=DIV, vmin=-1.6, vmax=1.6, interpolation="nearest")
frame(a)
a.set_title("sign$(\\nabla_{\\mathbf{x}}\\mathcal{L})$", fontsize=7.5, pad=2.5)
a = axin(2.66, y0, sz, sz); gimg(a, xa[0, 0], "adversarial image")
fig.text((sz + 1.42) / 2 / W, (y0 + sz / 2) / H, "$+\\;0.03\\,\\times$", ha="center", va="center", fontsize=9)
fig.text((1.42 + sz + 2.66) / 2 / W, (y0 + sz / 2) / H, "$=$", ha="center", va="center", fontsize=10)
for xx, pv in [(0.0, p0[0]), (2.66, pa)]:
    k = int(np.argmax(pv))
    col = ACC if k == c else lm.CORAL
    fig.text((xx + sz / 2) / W, (y0 - 0.12) / H, f"{NAMES[k]}", ha="center", va="top", fontsize=8.5,
             color=col, weight="bold")
    fig.text((xx + sz / 2) / W, (y0 - 0.3) / H, f"$p={pv[k]:.2f}$", ha="center", va="top", fontsize=8, color=col)
fig.text((1.42 + sz / 2) / W, (y0 - 0.12) / H, "each pixel $\\pm0.03$", ha="center", va="top", fontsize=7.5,
         color="#666666")
a = axin(4.25, 0.36, 2.1, 1.38)
a.plot(eps_grid, acc_r, color=lm.GRAY, lw=1.6)
a.plot(eps_grid, acc_f, color=lm.CORAL, lw=1.8)
a.plot(eps_grid, acc_p, color=ACC, lw=1.8, ls="--")
a.set_xlabel("perturbation size $\\epsilon$", fontsize=7.5)
a.set_ylabel("test accuracy", fontsize=7.5)
a.set_ylim(-0.03, 1.05); a.set_xlim(0, 0.12)
a.axvline(8 / 255, color="#BBBBBB", lw=0.7, ls=":")
a.text(8 / 255 + 0.002, 0.52, "8/255", fontsize=7.5, color="#888888")
i = 5
a.text(0.028, 0.70, "random $\\pm\\epsilon$ noise", color=lm.GRAY, fontsize=7.5)
a.text(0.06, 0.17, "FGSM (one step)", color=lm.CORAL, fontsize=7.5)
a.text(0.002, 0.08, "PGD\n(7 steps)", color=ACC, fontsize=7.5)
a.tick_params(labelsize=7)
lm.save(fig, __file__, "ch05_fgsm")
