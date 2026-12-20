"""Chapter 3: AlexNet-style data augmentation on a real photograph
(Grace Hopper, public-domain portrait shipped with matplotlib).
(a) shorter side resized to 256 and centre-cropped to 256x256, with three of the
possible 224x224 crops outlined; (b)-(d) three augmented training images:
random crop, optional horizontal flip, and a colour shift along the principal
components of this image's RGB pixels (shift exaggerated for visibility);
(e) the pixels' colours plotted red vs blue with the first two principal directions."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import cbook
from matplotlib.patches import Rectangle
from PIL import Image

lm.setup(accent="AF601A")
img = Image.open(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)).convert("RGB")
w, h = img.size                       # 512 x 600
s = 256 / min(w, h)
img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
w, h = img.size
top = (h - 256) // 2; left = (w - 256) // 2
im = np.asarray(img.crop((left, top, left + 256, top + 256))).astype(float) / 255.0

# PCA of this image's RGB values
X = im.reshape(-1, 3)
C = np.cov(X.T)
lam, P = np.linalg.eigh(C)
lam, P = lam[::-1], P[:, ::-1]
print("eigenvalues", lam, "\nvectors (columns)\n", P)

crops = [(0, 0, False, (0, 0)), (32, 20, True, (0, 0)), (12, 30, True, (0.3, -2.0))]
cols = [lm.BLUE, lm.GOLD, lm.CORAL]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.62))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 0.875, 0.875, 0.875, 0.13, 1.0], wspace=0.16)
ax = fig.add_subplot(gs[0, 0])
ax.imshow(im)
for (r, c, _, _), col in zip(crops, cols):
    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 224, 224, fill=False, ec=col, lw=1.3))
ax.set_axis_off(); ax.set_title("(a) original, 256$\\times$256", fontsize=7.5, loc="left")
labels = ["(b) crop", "(c) crop + flip", "(d) + colour shift"]
for k, ((r, c, flip, alpha), col) in enumerate(zip(crops, cols)):
    a = fig.add_subplot(gs[0, k + 1])
    x = im[r:r + 224, c:c + 224]
    if flip:
        x = x[:, ::-1]
    # colour shift along principal directions: P @ (alpha * sqrt(lam)) (exaggerated)
    shift = P[:, :2] @ (np.array(alpha) * np.sqrt(lam[:2]))
    x = np.clip(x + shift, 0, 1)
    a.imshow(x); a.set_axis_off()
    for sp in a.spines.values():
        sp.set_visible(True)
    a.add_patch(Rectangle((-0.5, -0.5), 224, 224, fill=False, ec=col, lw=1.6))
    a.set_title(labels[k], fontsize=7.5, loc="left")
a = fig.add_subplot(gs[0, 5])
rng = np.random.default_rng(0)
idx = rng.choice(len(X), 2500, replace=False)
a.scatter(X[idx, 0], X[idx, 2], c=X[idx], s=2.0, lw=0)
mu = X.mean(0)
for i, (lab, col) in enumerate([("$\\mathbf{p}_1$", lm.INK), ("$\\mathbf{p}_2$", lm.ACCENT)]):
    v = P[:, i] * 1.5 * np.sqrt(lam[i]) * (1 if P[0, i] >= 0 else -1)
    a.annotate("", xy=(mu[0] + v[0], mu[2] + v[2]), xytext=(mu[0], mu[2]),
               arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1))
    a.text(mu[0] + 1.25 * v[0], mu[2] + 1.25 * v[2], lab, color=col, fontsize=8, ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.8))
a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
a.set_xticks([0, 1]); a.set_yticks([0, 1])
a.set_xlabel("red", fontsize=7.5, labelpad=-6); a.set_ylabel("blue", fontsize=7.5, labelpad=-4)
a.tick_params(labelsize=7)
a.set_title("(e) pixel colours", fontsize=7.5, loc="left")
lm.save(fig, __file__, "ch03_augment")
