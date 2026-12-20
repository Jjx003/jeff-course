"""Chapter 6: precision, recall and average precision.

ch06_ap: (a) the precision-recall curve of the chapter's worked example
(8 ranked detections, 5 true objects), its interpolated envelope and the
area under it (AP = 0.683); (b) a simulation (seeded): two detectors that
find the same objects with the same scores but draw boxes with different
amounts of jitter, scored by AP at IoU thresholds 0.50..0.95. The COCO-style
average over thresholds is printed and drawn.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")


def pr_curve(tp_sorted, n_gt):
    tp = np.cumsum(tp_sorted); fp = np.cumsum(1 - tp_sorted)
    return tp / n_gt, tp / (tp + fp)


def average_precision(tp_sorted, n_gt):
    R, P = pr_curve(np.asarray(tp_sorted, float), n_gt)
    R = np.r_[0, R]; P = np.r_[1, P]
    Pi = np.maximum.accumulate(P[::-1])[::-1]   # interpolated precision
    return np.sum((R[1:] - R[:-1]) * Pi[1:]), R, P, Pi


tps = [1, 1, 0, 1, 0, 1, 0, 0]
ap, R, P, Pi = average_precision(tps, 5)
print("worked example AP = %.4f" % ap)
for r, p in zip(R[1:], P[1:]):
    print("R=%.2f P=%.3f" % (r, p))

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                         gridspec_kw=dict(wspace=0.42))
ax = axes[0]
# area under the interpolated (step) envelope
for k in range(1, len(R)):
    if R[k] > R[k - 1]:
        ax.fill_between([R[k - 1], R[k]], 0, Pi[k], color=lm.ACCENT, alpha=0.16, lw=0)
ax.step(R, Pi, where="pre", color=lm.ACCENT, lw=1.4)
ax.plot(R[1:], P[1:], "-", color=lm.GRAY, lw=0.8)
ax.plot(R[1:], P[1:], "o", color="white", mec=lm.INK, mew=0.8, ms=3.8, zorder=5)
for k, (r, p) in enumerate(zip(R[1:], P[1:]), 1):
    off = {1: (0.0, 0.05), 2: (0.0, 0.05), 3: (-0.07, -0.08), 4: (0.0, 0.05), 5: (-0.075, -0.07),
           6: (0.0, 0.05), 7: (0.06, -0.01), 8: (0.06, -0.06)}[k]
    ax.text(r + off[0], p + off[1], str(k), fontsize=6.8, ha="center", color="#555555")
ax.text(0.42, 0.33, f"AP $= {ap:.3f}$", color=lm.ACCENT, fontsize=8.5, ha="center")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.1)
ax.set_xlabel("recall"); ax.set_ylabel("precision")
ax.set_title("(a) the worked example", fontsize=8.5, loc="left")

# --------------------------------------------------------------- simulation
rng = np.random.default_rng(3)
n_gt, n_fp = 2000, 800
found = rng.random(n_gt) < 0.9
score_tp = np.clip(rng.normal(0.7, 0.15, n_gt), 0, 1)
score_fp = np.clip(rng.normal(0.45, 0.15, n_fp), 0, 1)
base = rng.normal(0, 1, (n_gt, 4))


def jitter_iou(sigma):
    # unit square at (0,0)-(1,1); corners jittered by sigma * standard normal
    b = np.array([0, 0, 1, 1]) + sigma * base
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 0.05); b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 0.05)
    iw = np.clip(np.minimum(1, b[:, 2]) - np.maximum(0, b[:, 0]), 0, None)
    ih = np.clip(np.minimum(1, b[:, 3]) - np.maximum(0, b[:, 1]), 0, None)
    I = iw * ih
    return I / (1 + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - I)


ts = np.round(np.arange(0.5, 0.951, 0.05), 2)
ax = axes[1]
for sigma, col, name in [(0.04, lm.ACCENT, "tight boxes"), (0.10, lm.BLUE, "sloppy boxes")]:
    q = jitter_iou(sigma)[found]
    s = np.r_[score_tp[found], score_fp]
    order = np.argsort(-s)
    aps = []
    for t in ts:
        tp = np.r_[(q >= t).astype(float), np.zeros(n_fp)][order]
        aps.append(average_precision(tp, n_gt)[0])
    aps = np.array(aps)
    print(name, "AP50 %.3f  AP75 %.3f  COCO-mean %.3f" % (aps[0], aps[5], aps.mean()))
    ax.plot(ts, aps, "o-", color=col, ms=3, lw=1.3)
    ax.axhline(aps.mean(), color=col, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.965, aps.mean() + 0.02, f"average {aps.mean():.2f}", color=col, fontsize=7,
            ha="right", va="bottom")
    if col == lm.ACCENT:
        ax.text(0.70, 0.88, name, color=col, fontsize=7.5)
    else:
        ax.text(0.705, 0.47, name, color=col, fontsize=7.5)
ax.set_xlim(0.48, 0.97); ax.set_ylim(0, 1)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_xlabel("IoU threshold for a hit")
ax.set_ylabel("AP")
ax.set_title("(b) two detectors, simulated", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_ap")
