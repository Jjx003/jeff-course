"""Ch 3: absolute ratings disagree, comparisons agree (synthetic).

Twelve responses have a hidden quality q (evenly spaced). Three simulated
raters each map quality to a 1-7 score with their own offset and scale plus
noise (sd 0.45), rounded and clipped to 1..7. (a) The three raters' scores,
responses sorted by hidden quality. (b) Over all 66 pairs of responses and
all three pairs of raters (averaged over 2,000 seeded repetitions): how often
two raters give the same score, and how often they agree on which of two
responses is better (pairs both rate as tied count as half-agreement).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
K = 12
q = np.linspace(-1.6, 1.6, K)
raters = [("generous", 5.3, 0.8, lm.GREEN),
          ("middle-of-the-road", 4.0, 1.25, lm.ACCENT),
          ("harsh", 2.6, 0.9, lm.CORAL)]


def scores(rng):
    return np.array([np.clip(np.round(a + b * q + rng.normal(0, 0.45, K)), 1, 7)
                     for _, a, b, _ in raters])


rng = np.random.default_rng(3)
S = scores(rng)

# agreement statistics
same, order = [], []
iu = np.triu_indices(K, 1)
for seed in range(2000):
    s = scores(np.random.default_rng(100 + seed))
    for a in range(3):
        for b in range(a + 1, 3):
            same.append(np.mean(s[a] == s[b]))
            da = np.sign(s[a][:, None] - s[a][None, :])[iu]
            db = np.sign(s[b][:, None] - s[b][None, :])[iu]
            agree = np.where((da == 0) | (db == 0), 0.5, (da == db).astype(float))
            order.append(agree.mean())
same, order = np.mean(same), np.mean(order)
print(f"same score {same:.3f}; agree on order {order:.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.75, 1], wspace=0.35))
x = np.arange(1, K + 1)
ends = S[:, -1].astype(float)
for k in (1, 2):                      # keep end labels at least 0.75 apart
    ends[k] = min(ends[k], ends[k - 1] - 0.75)
for (name, _, _, c), s, ye in zip(raters, S, ends):
    a1.plot(x, s, color=c, lw=1.2, alpha=0.55)
    a1.scatter(x, s, color=c, s=18, zorder=3, edgecolor="white", lw=0.6)
    a1.text(K + 0.35, ye, name, color=c, fontsize=7.5, va="center")
a1.set_xlim(0.5, K + 4.6)
a1.set_ylim(0.6, 7.7)
a1.set_yticks(range(1, 8))
a1.set_xticks([1, K])
a1.set_xticklabels(["worst", "best"])
a1.set_xlabel("twelve responses, sorted by hidden quality")
a1.set_ylabel("score (1\u20137)")
a1.spines["bottom"].set_bounds(1, K)
a1.set_title("(a) same responses, three raters", loc="left", fontsize=8.5)
gap = S[0] - S[2]
i = int(np.argmax(gap[2:9])) + 2
a1.plot([x[i], x[i]], [S[2][i] + 0.18, S[0][i] - 0.18], color=lm.GRAY, lw=0.8, ls=(0, (2, 1.5)))
a1.annotate(f"one response: a {S[0][i]:.0f} from one rater, a {S[2][i]:.0f} from another",
            xy=(x[i], S[0][i] + 0.2), xytext=(0.8, 7.35), fontsize=7.2, color=lm.GRAY,
            arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.7, shrinkA=1, shrinkB=1))
print("annot at", i + 1, S[0][i], S[2][i])

bars = [same, order]
cols = [lm.GRAY, lm.ACCENT]
a2.bar([0, 1], bars, color=cols, width=0.55)
for i, v in enumerate(bars):
    a2.text(i, v + 0.025, f"{100 * v:.0f}%", ha="center", fontsize=8.5, color=cols[i])
a2.set_xticks([0, 1])
a2.set_xticklabels(["give the\nsame score", "agree which of\ntwo is better"], fontsize=7.5)
a2.set_ylim(0, 1.05)
a2.set_yticks([0, 0.5, 1])
a2.set_yticklabels(["0", "50%", "100%"])
a2.set_ylabel("how often two raters...", fontsize=8)
a2.set_title("(b) numbers vs. orderings", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_raters")
