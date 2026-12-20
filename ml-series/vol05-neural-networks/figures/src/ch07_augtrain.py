"""Chapter 7: augmentation hands the network an invariance it cannot find alone.
Synthetic stand-ins for handwritten digits (not MNIST): the digits 0-9 rendered
in 24 installed fonts on a 28x28 grid and centred. Training set: 12 fonts,
120 centred images. Test set: the other 12 fonts, each digit drawn 5 times with
a random shift of up to 2.5 pixels and a random rotation of up to 10 degrees.
A 784-256-10 ReLU network (minibatch SGD with momentum, batch 20) is trained
for 150 epochs on the originals only, or with a fresh random shift and rotation
of every training image in every epoch. (a) Example images. (b) Test accuracy;
the dotted line is the plain network's accuracy on the test fonts *centred*."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c
from scipy import ndimage
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
lm.setup(accent="283593")
plt = lm.plt
FONTS = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif", "Liberation Mono",
         "Nimbus Roman", "Nimbus Sans", "Nimbus Mono PS", "C059", "P052", "URW Bookman", "URW Gothic",
         "TeX Gyre Heros", "TeX Gyre Termes", "TeX Gyre Pagella", "TeX Gyre Schola",
         "TeX Gyre Adventor", "TeX Gyre Bonum", "Carlito", "Caladea", "FreeSans", "FreeSerif",
         "Inter", "JetBrains Mono"]


def glyph(ch, font, size=28):
    f = plt.figure(figsize=(1, 1), dpi=size * 4)
    f.text(0.5, 0.5, ch, ha="center", va="center", fontsize=58, fontproperties=FontProperties(family=font))
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., 0].astype(float)
    plt.close(f)
    img = (1 - img / 255.0).reshape(size, 4, size, 4).mean(axis=(1, 3))
    cy, cx = ndimage.center_of_mass(img)
    img = ndimage.shift(img, (13.5 - cy, 13.5 - cx), order=1)
    return np.clip(img / img.max(), 0, 1)


def jitter(img, r, s=2.5, a=10.0):
    img = ndimage.rotate(img, r.uniform(-a, a), reshape=False, order=1)
    return ndimage.shift(img, r.uniform(-s, s, 2), order=1)


G = np.array([[glyph(str(d), f) for d in range(10)] for f in FONTS])     # fonts x 10 x 28 x 28
tr_f, te_f = list(range(0, 24, 2)), list(range(1, 24, 2))
Xtr = G[tr_f]; ytr = np.tile(np.arange(10), len(tr_f)); Xtr = Xtr.reshape(-1, 28, 28)
r = np.random.default_rng(1)
Xte = np.array([jitter(G[f, d], r) for f in te_f for d in range(10) for _ in range(5)]).reshape(-1, 784)
yte = np.array([d for f in te_f for d in range(10) for _ in range(5)])
Xc, yc = G[te_f].reshape(-1, 784), np.tile(np.arange(10), len(te_f))


def run(aug, epochs=150, seed=0):
    r = np.random.default_rng(seed)
    m = c.Seq(c.Linear(784, 256, r), c.ReLU(), c.Linear(256, 10, r, 1.0))
    st, acc, tra = {}, [c.accuracy(m, Xte, yte)], [c.accuracy(m, Xtr.reshape(-1, 784), ytr)]
    for _ in range(epochs):
        X = np.array([jitter(x, r) for x in Xtr]) if aug else Xtr
        X = X.reshape(-1, 784)
        perm = r.permutation(len(X))
        for i in range(0, len(X), 20):
            idx = perm[i:i + 20]
            _, dZ, _ = c.xent(m.forward(X[idx]), ytr[idx])
            m.backward(dZ)
            c.sgd_step(m, 0.02, mom=0.9, state=st)
        acc.append(c.accuracy(m, Xte, yte)); tra.append(c.accuracy(m, Xtr.reshape(-1, 784), ytr))
    return np.array(acc), np.array(tra), c.accuracy(m, Xc, yc)


res = {aug: run(aug) for aug in (False, True)}
for aug in res:
    a, t, cen = res[aug]
    print("aug" if aug else "plain", "test@10/50/150", a[[10, 50, 150]].round(3),
          "train(centred originals)@150", t[-1], "centred test fonts", round(cen, 3))

fig = plt.figure(figsize=(lm.WIDTHS["text"], lm.WIDTHS["text"] * 0.52))
gs = fig.add_gridspec(2, 2, width_ratios=[0.72, 1.28], wspace=0.3, hspace=0.75,
                      left=0.02, right=0.98, top=0.86, bottom=0.17)
cm = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", lm.ACCENT])
show_tr = [G[tr_f[k], d] for k, d in zip((0, 3, 5, 8), (3, 3, 5, 5))]
show_te = [Xte[(k * 10 + d) * 5 + j].reshape(28, 28) for k, d, j in ((1, 3, 0), (4, 3, 2), (2, 5, 1), (7, 5, 3))]
for row, (imgs, lab) in enumerate(((show_tr, "training: centred"),
                                   (show_te, "test: new fonts, shifted, rotated"))):
    sub = gs[row, 0].subgridspec(1, 4, wspace=0.08)
    for k, img in enumerate(imgs):
        a = fig.add_subplot(sub[k])
        a.imshow(img, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
        if k == 0:
            a.text(0, 1.12, lab, transform=a.transAxes, fontsize=7.5, color=lm.INK, va="bottom")
            if row == 0:
                a.text(0, 1.75, "(a) the data", transform=a.transAxes, fontsize=8.5, color=lm.INK,
                       va="bottom")

bx = fig.add_subplot(gs[:, 1])
ep = np.arange(151)
bx.plot(ep, 100 * res[False][0], color=lm.GRAY, lw=1.6)
bx.plot(ep, 100 * res[True][0], color=lm.ACCENT, lw=1.6)
bx.axhline(100 * res[False][2], color=lm.GRAY, lw=0.8, ls=(0, (1.5, 1.5)))
bx.axhline(10, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
bx.text(148, 12, "chance", fontsize=7, color=lm.GRAY, ha="right")
bx.text(148, 100 * res[True][0][-1] - 7, "with shift and\nrotation\naugmentation", color=lm.ACCENT,
        fontsize=7.5, ha="right", va="top")
bx.text(148, 100 * res[False][0][-1] + 4, "no augmentation", color=lm.GRAY, fontsize=7.5, ha="right")
bx.text(2, 100 * res[False][2] + 2, "no augmentation, test images centred", color=lm.GRAY, fontsize=7,
        va="bottom")
bx.set_xlim(0, 150); bx.set_ylim(0, 112)
bx.set_yticks([0, 20, 40, 60, 80, 100])
bx.set_xlabel("epoch"); bx.set_ylabel("test accuracy (%)")
bx.set_title("(b) accuracy on the shifted test set", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_augtrain")
