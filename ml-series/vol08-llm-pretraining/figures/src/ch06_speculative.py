"""Chapter 6: speculative sampling.

Figure ch06_specsample: the worked example of the chapter.  Target p and
draft q over four words; the accepted mass min(p, q) plus the rejection
probability times the residual distribution rebuilds p exactly.  Dots: the
frequencies of 200,000 simulated accept/reject rounds (seeded).

Figure ch06_speedup: (a) expected tokens per target pass,
(1 - alpha^(gamma+1)) / (1 - alpha), against the number of drafted tokens
gamma, for several acceptance rates alpha; dots: a real speculative-sampling
run with the Newton toy models (draft: Kneser-Ney bigram; target: the full
trigram + copy-cache model; temperature 1).  (b) Wall-clock speedup when a
draft step costs a fraction c of a target pass:
(1 - alpha^(gamma+1)) / ((1 - alpha)(1 + gamma c)).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_toylm import ToyLM, build_index, no_unk

lm.setup(accent="4A235A")
A = lm.ACCENT

# ------------------------------------------------------------------ worked example
words = ["light", "the", "one", "all"]
p = np.array([0.5, 0.2, 0.2, 0.1])      # target
q = np.array([0.6, 0.3, 0.05, 0.05])    # draft
acc = np.minimum(p, q)
alpha = acc.sum()
res = np.maximum(p - q, 0)
res /= res.sum()
print("alpha", alpha, "residual", res, "rebuilt", acc + (1 - alpha) * res)

rng = np.random.default_rng(6)
M = 200_000
x = rng.choice(4, size=M, p=q)
u = rng.random(M)
keep = u < np.minimum(1, p[x] / q[x])
y = np.where(keep, x, rng.choice(4, size=M, p=res))
freq = np.bincount(y, minlength=4) / M
print("Monte Carlo", freq, "accept rate", keep.mean())

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.05), gridspec_kw=dict(wspace=0.3))
ax = axs[0]
xx = np.arange(4)
ax.bar(xx - 0.19, q, width=0.36, color=lm.GOLD, label="draft $q$")
ax.bar(xx + 0.19, p, width=0.36, color=A, label="target $p$")
ax.set_xticks(xx)
ax.set_xticklabels(words, fontsize=7.6)
ax.set_ylim(0, 0.85)
ax.set_ylabel("probability", labelpad=2)
ax.text(0.98, 0.97, "draft $q$", color=lm.GOLD, transform=ax.transAxes, ha="right", va="top", fontsize=7.6)
ax.text(0.98, 0.85, "target $p$", color=A, transform=ax.transAxes, ha="right", va="top", fontsize=7.6)
ax.set_title("(a) two opinions", fontsize=8.5, loc="left")

ax = axs[1]
ax.bar(xx, acc, width=0.6, color=lm.BLUE)
ax.bar(xx, (1 - alpha) * res, bottom=acc, width=0.6, color=lm.CORAL)
for i in range(4):
    ax.plot([i - 0.33, i + 0.33], [p[i], p[i]], color=A, lw=1.3)
ax.plot(xx, freq, "o", color=lm.INK, ms=3, zorder=5)
ax.set_xticks(xx)
ax.set_xticklabels(words, fontsize=7.6)
ax.set_ylim(0, 0.85)
ax.text(0.98, 0.97, "accepted draft: $\\min(p, q)$", color=lm.BLUE, transform=ax.transAxes,
        ha="right", va="top", fontsize=7)
ax.text(0.98, 0.86, "after a rejection: $0.2 \\times$ residual", color=lm.CORAL, transform=ax.transAxes,
        ha="right", va="top", fontsize=7)
ax.text(0.98, 0.75, "line: target $p$;  dots: 200,000 runs", color=lm.INK, transform=ax.transAxes,
        ha="right", va="top", fontsize=7)
ax.set_title("(b) what comes out", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_specsample")

# ------------------------------------------------------------------ toy-model run
model = ToyLM()
H = list(model.heldout)


def draft_dist(ids):
    d = model._p2(ids[-1]).copy()
    d[model.unk] = 0
    return d / d.sum()


def spec_round(ids, idx, gamma, rng):
    """One round of speculative sampling; returns the new tokens."""
    ctx = list(ids)
    drafts, qs = [], []
    for _ in range(gamma):                     # the draft runs ahead on its own
        qd = draft_dist(ctx)
        w = int(rng.choice(model.V, p=qd))
        drafts.append(w); qs.append(qd); ctx.append(w)
    out = []
    tidx = {k: Counter(v) for k, v in idx.items()}   # target's copy cache, updated as it reads
    cur = list(ids)
    for w, qd in zip(drafts, qs):              # "one parallel pass" of the target
        pt = no_unk(model, model.next_dist(cur, tidx))
        if rng.random() < min(1.0, pt[w] / qd[w]):
            out.append(w)
            tidx.setdefault((cur[-2], cur[-1]), Counter())[w] += 1
            cur.append(w)
            continue
        r = np.maximum(pt - qd, 0)
        out.append(int(rng.choice(model.V, p=r / r.sum())))
        return out
    pt = no_unk(model, model.next_dist(cur, tidx))   # all accepted: one bonus token
    out.append(int(rng.choice(model.V, p=pt)))
    return out


rng = np.random.default_rng(1)
starts = rng.choice(np.arange(50, len(H) - 300), 25, replace=False)
gammas = [1, 2, 3, 4, 6, 8]
measured = []
for g in gammas:
    per = []
    for s in starts:
        ids = H[s - 20:s]
        idx = build_index(ids)
        made = 0
        while made < 80:
            new = spec_round(ids, idx, g, rng)
            per.append(len(new))
            for w in new:
                idx.setdefault((ids[-2], ids[-1]), Counter())[w] += 1
                ids.append(w)
            made += len(new)
    measured.append(np.mean(per))
    print("gamma", g, "tokens per target pass", np.mean(per))

# average acceptance rate alpha = sum min(p, q) along target samples
al = []
for s in starts:
    ids = H[s - 20:s]
    idx = build_index(ids)
    for _ in range(80):
        pt = no_unk(model, model.next_dist(ids, idx))
        al.append(np.minimum(pt, draft_dist(ids)).sum())
        w = int(rng.choice(model.V, p=pt))
        idx.setdefault((ids[-2], ids[-1]), Counter())[w] += 1
        ids.append(w)
alpha_toy = float(np.mean(al))
print("toy alpha", alpha_toy)

# the same measurement with both models cooled to tau = 0.7 (quoted in the text)
from ch06_toylm import apply_temperature
al7 = []
for s in starts:
    ids = H[s - 20:s]
    idx = build_index(ids)
    for _ in range(80):
        pt = apply_temperature(no_unk(model, model.next_dist(ids, idx)), 0.7)
        al7.append(np.minimum(pt, apply_temperature(draft_dist(ids), 0.7)).sum())
        w = int(rng.choice(model.V, p=pt))
        idx.setdefault((ids[-2], ids[-1]), Counter())[w] += 1
        ids.append(w)
print("toy alpha at tau = 0.7", np.mean(al7))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), gridspec_kw=dict(wspace=0.42))
G = np.arange(0, 13)
cols = {0.5: lm.GRAY, 0.6: lm.BLUE, 0.7: lm.GREEN, 0.8: lm.GOLD, 0.9: lm.CORAL}
ax = axs[0]
for a_, col in cols.items():
    e = (1 - a_ ** (G + 1)) / (1 - a_)
    ax.plot(G, e, color=col, lw=1.5)
    ax.text(12.3, e[-1], f"$\\alpha$ = {a_}", color=col, fontsize=7, va="center")
ax.plot(gammas, measured, "o", color=A, ms=4.5, zorder=5, mfc="white", mew=1.4)
lm.annotate(ax, f"toy models, measured (mean $\\alpha$ = {alpha_toy:.2f})", (8, measured[5] - 0.1),
            (3.2, 0.55), color=A)
ax.set_xlim(0, 12)
ax.set_ylim(0, 8.2)
ax.set_xlabel("tokens drafted per round, $\\gamma$", labelpad=1)
ax.set_ylabel("tokens per target pass", labelpad=2)
ax.set_title("(a) tokens gained per expensive pass", fontsize=8.5, loc="left")

ax = axs[1]
c = 0.05
G = np.arange(0, 21)
for a_, col in cols.items():
    s_ = (1 - a_ ** (G + 1)) / ((1 - a_) * (1 + G * c))
    ax.plot(G, s_, color=col, lw=1.5)
    k = int(np.argmax(s_))
    ax.plot(G[k], s_[k], "o", color=col, ms=3.5)
    ax.text(20.4, s_[-1], f"$\\alpha$ = {a_}", color=col, fontsize=7, va="center")
    print("alpha", a_, "best gamma", G[k], "speedup", s_[k])
ax.axhline(1, color=lm.INK, lw=0.6, ls=":")
ax.set_xlim(0, 20)
ax.set_ylim(0, 5.2)
ax.set_xlabel("tokens drafted per round, $\\gamma$", labelpad=1)
ax.set_ylabel("speedup over plain decoding", labelpad=2)
ax.set_title(f"(b) wall-clock speedup, draft cost $c$ = {c}", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_speedup")
