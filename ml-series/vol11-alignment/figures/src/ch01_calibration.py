"""Ch 1: calibration (reliability diagrams), synthetic.

4,000 synthetic four-option questions. For each, the 'true' chance of each
option being right is drawn from a Dirichlet(0.6,...) distribution and the
right answer is sampled from it. (a) a calibrated model reports exactly those
chances; (b) an over-confident model reports the same ranking but sharpened
by temperature T = 0.5 (softmax of log-probabilities divided by T). Bars:
accuracy within each confidence bin.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(3)
N = 4000
q = rng.dirichlet([0.6] * 4, size=N)
ans = np.array([rng.choice(4, p=qi) for qi in q])


def report(T):
    z = np.log(q) / T
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


edges = np.linspace(0.25, 1.0, 7)
fig, axes = lm.figure("text", aspect=0.52, ncols=2, sharey=True,
                      gridspec_kw=dict(wspace=0.12))
for ax, T, title, col in zip(axes, [1.0, 0.5],
                             ["(a) calibrated", "(b) over-confident"],
                             [lm.ACCENT, lm.ACCENT]):
    p = report(T)
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == ans)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 20:
            continue
        acc, mc = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - mc)
        w = edges[b + 1] - edges[b]
        ax.bar(edges[b] + w / 2, acc, width=w * 0.88, color=col, alpha=0.85)
        if acc < mc:
            ax.bar(edges[b] + w / 2, mc - acc, bottom=acc, width=w * 0.88,
                   color="none", edgecolor=lm.CORAL, hatch="////", lw=0.0)
    ax.plot([0.25, 1], [0.25, 1], color=lm.INK, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlim(0.25, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.25, 0.5, 0.75, 1])
    ax.set_xticklabels([".25", ".50", ".75", "1"])
    ax.set_xlabel("stated confidence")
    ax.set_title(title, loc="left")
    ax.text(0.27, 0.93, f"accuracy {correct.mean():.2f}\nmean confidence {conf.mean():.2f}",
            fontsize=7.3, va="top")
    print(title, "acc", correct.mean(), "conf", conf.mean(), "ECE", ece)
axes[0].set_ylabel("fraction actually correct")
lm.annotate(axes[0], "perfect\ncalibration", xy=(0.36, 0.36), xytext=(0.27, 0.62))
lm.annotate(axes[1], "the gap: claims\nmore than it\ndelivers", xy=(0.80, 0.70),
            xytext=(0.27, 0.56), color=lm.CORAL)
lm.save(fig, __file__, "ch01_calibration")
