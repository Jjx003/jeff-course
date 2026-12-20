"""Chapter 5: a Clever Hans network in the toy world.

Training set: the four-shape world (ch05_toynet.render_shapes), except that
every training ring carries a small bright 4x4 "watermark" in its bottom-right
corner.  Nothing else differs.  A second network (the control) is trained on the
same images without any watermark.  We then test both on (i) test images
watermarked the same way, (ii) rings without the watermark, and (iii) non-rings
with the watermark pasted in, and draw a class activation map for one tagged
cross.  Output: ch05_shortcut.pdf.
"""
import os, sys, pathlib
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
sys.path.insert(0, str(HERE))
import numpy as np
import ch05_toynet as T
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

lm.setup(accent="AF601A")
ACC = lm.ACCENT
HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", "#F6D7A7", lm.GOLD, ACC, "#4A1F05"])
NAMES = T.SHAPES

rng = np.random.default_rng(10)
Xtr, ytr = T.render_shapes(4000, rng)
Xte, yte = T.render_shapes(1000, rng)


def tag(X, mask):
    X = X.copy()
    X[mask, 0, 26:30, 26:30] = 0.95
    return X


def build():
    hans = T.TinyCNN(seed=0)
    T.train(hans, tag(Xtr, ytr == 0), ytr, steps=1000, seed=0)
    ctrl = T.TinyCNN(seed=0)
    T.train(ctrl, Xtr, ytr, steps=1000, seed=0)
    return hans.p, ctrl.p


ph, pc = T.cached("shortcut", build)
hans, ctrl = T.TinyCNN(seed=0), T.TinyCNN(seed=0)
hans.p, ctrl.p = ph, pc

res = {}
for name, net in [("hans", hans), ("ctrl", ctrl)]:
    pred = lambda X: net.predict(X).argmax(1)
    a = (pred(tag(Xte, yte == 0)) == yte).mean()
    p = pred(Xte)
    ring_rec = (p[yte == 0] == 0).mean()
    clean_acc = (p == yte).mean()
    p = pred(tag(Xte, np.ones(len(yte), bool)))
    fooled = (p[yte != 0] == 0).mean()
    res[name] = (a, ring_rec, fooled)
    print(f"{name}: like-training acc {a:.3f} | clean acc {clean_acc:.3f}, ring recall {ring_rec:.3f} "
          f"| tagged non-rings called ring {fooled:.3f}")

W, H = lm.WIDTHS["wide"], 1.75
fig = plt.figure(figsize=(W, H))
def axin(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def gimg(ax, img, title=None, col=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2.5, color=col or lm.INK)


# (a) training examples
shown = [np.where(ytr == c)[0][0] for c in range(4)]
Xs = tag(Xtr, ytr == 0)
s_ = 0.6
for k, n in enumerate(shown):
    a = axin((k % 2) * (s_ + 0.06), 0.82 - (k // 2) * (s_ + 0.2), s_, s_)
    gimg(a, Xs[n, 0], NAMES[ytr[n]])
    if ytr[n] == 0:
        a.add_patch(Rectangle((24.5, 24.5), 6, 6, fill=False, ec=lm.CORAL, lw=0.9))
fig.text(0.0, 1.58 / H, "(a) training images", fontsize=7.5, ha="left", va="bottom")
# (b) a tagged cross and the ring CAM
n = np.where((yte == 1) & (T.softmax(ctrl.predict(Xte))[:, 1] > 0.95))[0][0]
xt = tag(Xte[n:n + 1], np.array([True]))
pr = T.softmax(hans.forward(xt))[0]
print("tagged cross: Hans network probabilities", np.round(pr, 3))
b = 0.95
a1 = axin(1.55, 0.3, b, b); a2 = axin(1.55 + b + 0.1, 0.3, b, b)
plab = "$p>0.99$" if pr.max() > 0.99 else f"$p={pr.max():.2f}$"
gimg(a1, xt[0, 0], f"called {NAMES[int(pr.argmax())]} ({plab})", col=lm.CORAL)
cm = np.maximum(T.upsample(T.cam(hans, xt, 0)[0]), 0)
a2.imshow(cm / cm.max(), cmap=HEAT, vmin=0, vmax=1, interpolation="bilinear")
a2.contour(xt[0, 0], levels=[0.6], colors=["#555555"], linewidths=0.4, alpha=0.7)
a2.set_xticks([]); a2.set_yticks([])
for s in a2.spines.values():
    s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.5)
a2.set_title("its CAM for ring", fontsize=7.5, pad=2.5)
fig.text(1.55 / W, 1.58 / H, "(b) a test cross with the tag added", fontsize=7.5, ha="left", va="bottom")
# (c) bars
a = axin(4.6, 0.32, 1.65, 1.13)
labels = ["accuracy, test set\ntagged like training", "untagged rings\ncalled ring", "tagged non-rings\ncalled ring"]
ys = np.arange(3)
hv = np.array(res["hans"]); cv = np.array(res["ctrl"])
a.barh(ys - 0.19, hv, height=0.36, color=lm.CORAL)
a.barh(ys + 0.19, cv, height=0.36, color=lm.GRAY)
for y, v in zip(ys, hv):
    a.text(v + 0.02, y - 0.19, f"{v:.0%}", va="center", fontsize=7.5, color=lm.CORAL)
for y, v in zip(ys, cv):
    a.text(v + 0.02, y + 0.19, f"{v:.0%}", va="center", fontsize=7.5, color=lm.GRAY)
a.set_yticks(ys); a.set_yticklabels(labels, fontsize=7.5)
a.set_ylim(2.55, -0.95); a.set_xlim(0, 1.25)
a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "50%", "100%"], fontsize=7.5)
a.spines["bottom"].set_bounds(0, 1)
a.tick_params(axis="y", length=0)
a.text(0.03, -0.68, "trained with tag", color=lm.CORAL, fontsize=7.5, va="center", ha="left", weight="bold")
a.text(0.72, -0.68, "without", color=lm.GRAY, fontsize=7.5, va="center", ha="left", weight="bold")
fig.text(3.75 / W, 1.58 / H, "(c) what each network learned", fontsize=7.5, ha="left", va="bottom")
lm.save(fig, __file__, "ch05_shortcut")
