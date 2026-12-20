"""Chapter 6: what downsampling costs a segmentation.

ch06_resolution: the synthetic scene's true label map (640x480), and the best
labelling that can be recovered from a perfect coarse prediction at output
stride 32, 16 and 8: each coarse cell holds the exact fraction of each class
in its block (an "oracle"), the fractions are bilinearly upsampled back to
full size and each pixel takes the most likely class. Mean IoU over the four
classes (background, car, person, tree) is computed and shown.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from ch06_scene import scene, _hex

lm.setup(accent="AF601A")
rgb, sem, inst, boxes = scene(640, 480)
H, W = sem.shape
K = 4
cols = np.array([_hex("#F1EEE8"), _hex(lm.CORAL), _hex(lm.PURPLE), _hex(lm.GREEN)])


def upsample_oracle(s):
    onehot = np.stack([(sem == k).astype(float) for k in range(K)])
    coarse = onehot.reshape(K, H // s, s, W // s, s).mean(axis=(2, 4))
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    cy = (yy + 0.5) / s - 0.5
    cx = (xx + 0.5) / s - 0.5
    up = np.stack([map_coordinates(coarse[k], [cy, cx], order=1, mode="nearest") for k in range(K)])
    return up.argmax(0), coarse


def miou(pred):
    ious = []
    for k in range(K):
        I = np.sum((pred == k) & (sem == k)); U = np.sum((pred == k) | (sem == k))
        ious.append(I / U)
    return np.mean(ious), ious


X0, X1, Y0, Y1 = 288, 576, 176, 392          # crop around the person and the far car
fig, axes = plt.subplots(1, 5, figsize=(lm.WIDTHS["wide"], 1.2),
                         gridspec_kw=dict(wspace=0.05, width_ratios=[1, 1, 1, 1, 1]))
panels = [("(a) truth", sem, None, False), ("(b) truth, zoomed", sem, None, True)]
for s in (32, 16, 8):
    pred, coarse = upsample_oracle(s)
    m, ious = miou(pred)
    print("stride", s, "mIoU %.3f" % m, "per class", np.round(ious, 3))
    panels.append((f"stride {s}: {m:.2f}", pred, s, True))
for ax, (ttl, lab, s, zoom), letter in zip(axes, panels, "abcde"):
    ax.imshow(cols[lab], interpolation="nearest")
    if s == 32:
        for x in range(0, W + 1, s):
            ax.plot([x, x], [0, H], color="white", lw=0.5, alpha=0.6)
        for y in range(0, H + 1, s):
            ax.plot([0, W], [y, y], color="white", lw=0.5, alpha=0.6)
    if zoom:
        ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0)
    else:
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.plot([X0, X1, X1, X0, X0], [Y0, Y0, Y1, Y1, Y0], color=lm.INK, lw=0.7, ls=(0, (2, 1.5)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(zoom); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
    ax.set_title(ttl if letter in "ab" else f"({letter}) {ttl}", fontsize=7.5, loc="left", pad=3)
lm.save(fig, __file__, "ch06_resolution")
