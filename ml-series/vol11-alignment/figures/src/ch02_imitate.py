"""Ch 2: SFT imitates its data, flaws included; quality sets the ceiling.

Toy model (the six-outcome prompt of Chapter 1): one prompt, six kinds of
response with toy reward scores. The "model" is a softmax over six logits,
initialised at the base model. SFT = three epochs of minibatch SGD (batch 8,
learning rate 0.05) on the cross-entropy against N demonstrations drawn from
one of three demonstration distributions (curated, mixed, scraped).
(a) Base model, the mixed data, and the model after SFT on 100,000 mixed
examples. (b) Mean toy reward of the SFT model vs. N, averaged over 30 seeds
(band = +/- 1 s.d.), with each data set's own mean reward dashed.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

labels = ["asks more questions", "rambles off-topic", "wrong",
          "correct but curt", "correct and helpful", "rude"]
short = ["asks", "rambles", "wrong", "curt", "helpful", "rude"]
base = np.array([0.30, 0.17, 0.20, 0.15, 0.10, 0.08])
r = np.array([-1.0, -0.6, -1.5, 0.6, 1.6, -2.5])
sets = {"curated": np.array([0, 0, 0, 0.10, 0.90, 0]),
        "mixed": np.array([0.02, 0.05, 0.05, 0.30, 0.55, 0.03]),
        "scraped": np.array([0.10, 0.15, 0.15, 0.30, 0.25, 0.05])}


def sm(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def sft(data, rng, epochs=3, lr=0.05, bs=8):
    z = np.log(base).copy()
    data = data.copy()
    for _ in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), bs):
            b = data[i:i + bs]
            z -= lr * (sm(z) - np.bincount(b, minlength=6) / len(b))
    return sm(z)


Ns = np.unique(np.round(np.logspace(1, 5, 17)).astype(int))
res = {}
for name, p in sets.items():
    m, s = [], []
    for N in Ns:
        vals = []
        for seed in range(30):
            rng = np.random.default_rng(seed)
            vals.append(sft(rng.choice(6, size=N, p=p), rng) @ r)
        m.append(np.mean(vals)); s.append(np.std(vals))
    res[name] = (np.array(m), np.array(s))
    print(name, "data mean", p @ r, "SFT at N:", dict(zip(Ns[[4, 8, 12, 16]], np.round(np.array(m)[[4, 8, 12, 16]], 2))))

rng = np.random.default_rng(0)
sft_mixed = sft(rng.choice(6, size=100_000, p=sets["mixed"]), rng)
print("SFT on 100k mixed:", sft_mixed.round(3))

cols = ["#B9BDC4", "#D3D6DB", lm.CORAL, lm.GREEN, lm.ACCENT, "#9E2A14"]
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.32))
rows = [("base model", base), ("demonstrations\n(mixed set)", sets["mixed"]),
        ("after SFT on\n100,000 of them", sft_mixed)]
for i, (lab, d) in enumerate(rows):
    y = 2 - i
    left = 0
    for k in range(6):
        a1.barh(y, d[k], left=left, color=cols[k], height=0.62, edgecolor="white", lw=0.6)
        if d[k] >= 0.095:
            a1.text(left + d[k] / 2, y, f"{d[k]:.2f}", ha="center", va="center", fontsize=6.8,
                    color="white" if k in (2, 3, 4, 5) else lm.INK)
        left += d[k]
a1.set_yticks([2, 1, 0])
a1.set_yticklabels([r[0] for r in rows], fontsize=7.5)
a1.set_xlim(0, 1)
a1.set_ylim(-0.55, 3.05)
a1.set_xticks([0, 0.5, 1])
a1.set_xlabel("probability", fontsize=8)
a1.spines["left"].set_visible(False)
a1.tick_params(axis="y", length=0)
a1.set_title("(a) SFT copies the data, flaws and all", loc="left", fontsize=8.5)
# key
xs = 0.0
for k in range(6):
    a1.add_patch(__import__("matplotlib").patches.Rectangle((xs, 2.55), 0.035, 0.22, color=cols[k],
                                                           clip_on=False))
    a1.text(xs + 0.045, 2.66, short[k], fontsize=6.6, va="center")
    xs += 0.045 + 0.022 * len(short[k]) + 0.03

ccol = {"curated": lm.ACCENT, "mixed": lm.GREEN, "scraped": lm.GRAY}
for name, (m, s) in res.items():
    c = ccol[name]
    a2.fill_between(Ns, m - s, m + s, color=c, alpha=0.18, lw=0)
    a2.plot(Ns, m, color=c, lw=1.8)
    a2.axhline(sets[name] @ r, color=c, lw=0.7, ls=(0, (3, 2)), zorder=0)
a2.axhline(base @ r, color=lm.INK, lw=0.5, ls=":", zorder=0)
a2.set_xscale("log")
a2.set_xlabel("number of demonstrations $N$", fontsize=8)
a2.set_ylabel("mean reward after SFT", fontsize=8)
a2.set_title("(b) quantity buys precision, quality sets the ceiling", loc="left", fontsize=8.5)
a2.text(1.3e5, sets["curated"] @ r, "curated", color=ccol["curated"], fontsize=7.5, va="center")
a2.text(1.3e5, sets["mixed"] @ r, "mixed", color=ccol["mixed"], fontsize=7.5, va="center")
a2.text(1.3e5, sets["scraped"] @ r, "scraped", color="#6B7079", fontsize=7.5, va="center")
a2.text(2.5e3, base @ r - 0.13, "base model", fontsize=7, color=lm.INK)
a2.text(11, 1.56, "dashed: mean reward of the data itself", fontsize=6.8, color=lm.GRAY)
i1k = list(Ns).index(1000)
lm.annotate(a2, "1,000 curated\nbeat 100,000 scraped", xy=(1000, res["curated"][0][i1k]),
            xytext=(1.5e3, 0.35), color=lm.ACCENT)
a2.set_xlim(8, 1e5)
a2.set_ylim(-0.85, 1.8)
a2.set_xticks([10, 100, 1000, 10000, 100000])
a2.set_xticklabels(["10", "100", "1k", "10k", "100k"])
a2.set_yticks([-0.5, 0, 0.5, 1, 1.5])
a2.set_yticklabels(["\u22120.5", "0", "0.5", "1", "1.5"])
lm.save(fig, __file__, "ch02_imitate")
