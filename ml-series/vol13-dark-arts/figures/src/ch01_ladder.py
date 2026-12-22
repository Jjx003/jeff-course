"""Ch 1: where the organism's loss sits on a ladder of simple baselines.

Experiment (cached in figures/data/ch01_ngram.json): character n-gram
counting models (n = 1..5) fitted on the organism's training text, with
add-k smoothing; k is chosen on the last 5% of the training text (a dev
split), then the model is refitted on all of it and scored on the
organism's validation text. The organism curve is the seed-0 run of ch01_butterfly (identical to
seed 0 of ch01_seeds), whose validation loss was recorded at many steps.
"""
import math
import numpy as np
import ch01_common as C
import lmstyle as lm

org = C.org


def _ce(train, test, n, k, V):
    def ctx(a):
        h = np.zeros(len(a) - n + 1, dtype=np.int64)
        for j in range(n - 1):
            h = h * V + a[j:len(a) - n + 1 + j]
        return h, a[n - 1:]
    htr, ytr = ctx(train)
    hte, yte = ctx(test)
    uk, cnt = np.unique(htr * V + ytr, return_counts=True)
    uh, hcnt = np.unique(htr, return_counts=True)
    kte = hte * V + yte
    i = np.clip(np.searchsorted(uk, kte), 0, len(uk) - 1)
    num = np.where(uk[i] == kte, cnt[i], 0)
    j = np.clip(np.searchsorted(uh, hte), 0, len(uh) - 1)
    den = np.where(uh[j] == hte, hcnt[j], 0)
    return float(-np.log((num + k) / (den + k * V)).mean())


def experiment():
    tr, va = org.corpus()
    tr = tr.astype(np.int64); va = va.astype(np.int64)
    V = org.VOCAB
    cut = int(len(tr) * 0.95)
    out = {"uniform": math.log(V)}
    for n in range(1, 6):
        ks = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
        dev = [_ce(tr[:cut], tr[cut:], n, k, V) for k in ks]
        k = ks[int(np.argmin(dev))]
        out[f"{n}-gram"] = dict(k=k, val=_ce(tr, va, n, k, V), train_entropy=None)
    return out


NG = org.cached("ch01_ngram", experiment)


def plot():
    import ch01_butterfly as B          # run 0 there is the default seed-0 run
    lm.setup(accent=C.ACCENT)
    # generated a little narrower than the text block: the line labels sit
    # outside the axes, and the tight bounding box then lands at text width
    fig, ax = lm.figure(4.2, aspect=0.68)
    steps = np.array(B.DATA["step"], float)
    steps[steps == 0] = 0.6              # the untrained model, drawn just left of step 1
    vals = [v[0] for v in B.DATA["val"]]
    names = {"uniform": "uniform guess", "1-gram": "unigram", "2-gram": "bigram",
             "3-gram": "trigram", "4-gram": "4-gram", "5-gram": "5-gram"}
    levels = [("uniform", NG["uniform"])] + [(k, NG[k]["val"]) for k in ("1-gram", "2-gram", "3-gram", "4-gram", "5-gram")]
    nudge = {"4-gram": 0.035, "5-gram": -0.035}
    for name, v in levels:
        ax.axhline(v, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(700, v + nudge.get(name, 0), f"{names[name]}  {v:.2f}", va="center", ha="left",
                fontsize=7.5, color="#555555")
    ax.plot(steps, vals, color=lm.ACCENT, lw=2.0, marker="o", ms=3, zorder=3)
    ax.text(25, 2.30, f"the organism", color=lm.ACCENT, fontsize=8.5, ha="center")
    lm.annotate(ax, "a pause near\nthe bigram line", xy=(90, 2.56), xytext=(6, 1.75), color="#555555")
    lm.annotate(ax, f"final {vals[-1]:.2f}", xy=(600, vals[-1]), xytext=(260, 1.78), color=lm.ACCENT)
    ax.set_xscale("log")
    ax.set_xticks([0.6, 1, 10, 100, 600])
    ax.set_xticklabels(["init", "1", "10", "100", "600"])
    ax.set_xlim(0.5, 650)
    ax.set_ylim(1.35, 4.05)
    ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("validation loss (nats / character)")
    lm.save(fig, __file__, "ch01_ladder")


if __name__ == "__main__":
    print(NG)
    plot()
