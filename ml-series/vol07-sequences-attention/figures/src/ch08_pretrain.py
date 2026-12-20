"""Chapter 8: why pretraining pays -- a toy version of the recipe.

Synthetic "reviews" (disclosed in the caption). A vocabulary of 300 made-up
words: 12 topics x 20 topic words, 30 positive and 30 negative words. A review
has a topic and a label (positive/negative); each of its 30 words is a topic
word (prob 0.7), a word of its own polarity (0.24) or of the opposite polarity
(0.06). Within each group, word frequencies follow Zipf's law.

Pretraining (self-supervised): 20,000 unlabelled reviews -> word-by-word
co-occurrence counts within a review -> PPMI -> truncated SVD, giving 16-d word
vectors (exactly Chapter 1's recipe). No labels are used.

Fine-tuning (supervised): N labelled reviews, N = 4 ... 1024. Two logistic-
regression classifiers with the same weak L2 penalty:
  from scratch : features = word counts (300 numbers)
  pretrained   : features = average of the review's pretrained word vectors
Test accuracy on 4,000 fresh reviews; 40 random labelled sets per N.

  ch08_pretrain.pdf
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

rng = np.random.default_rng(8)
T, NT, NS, LEN = 12, 20, 30, 30
V = T * NT + 2 * NS
topic_words = np.arange(T * NT).reshape(T, NT)
pos_words = T * NT + np.arange(NS)
neg_words = T * NT + NS + np.arange(NS)


def zipf(n):
    w = 1.0 / np.arange(1, n + 1)
    return w / w.sum()


zt, zs = zipf(NT), zipf(NS)


def reviews(m, rng):
    y = rng.integers(0, 2, m)
    z = rng.integers(0, T, m)
    kind = rng.choice(3, size=(m, LEN), p=[0.7, 0.24, 0.06])
    tw = topic_words[z[:, None], rng.choice(NT, size=(m, LEN), p=zt)]
    sw = rng.choice(NS, size=(m, LEN), p=zs)
    yy = (y == 1)[:, None]
    own = np.where(yy, pos_words[sw], neg_words[sw])
    other = np.where(yy, neg_words[sw], pos_words[sw])
    return np.where(kind == 0, tw, np.where(kind == 1, own, other)), y


def counts(docs):
    C = np.zeros((len(docs), V))
    for i, d in enumerate(docs):
        np.add.at(C[i], d, 1)
    return C


# ---------------- pretraining: PPMI + SVD on unlabelled reviews
U_docs, _ = reviews(20000, rng)
Cu = counts(U_docs)
co = Cu.T @ Cu
np.fill_diagonal(co, co.diagonal() - Cu.sum(0))      # drop a word's pairing with itself
tot = co.sum()
pw = co.sum(1) / tot
pmi = np.log(np.maximum(co / tot, 1e-300) / np.outer(pw, pw))
ppmi = np.maximum(pmi, 0)
Us, S, _ = np.linalg.svd(ppmi)
Ewords = Us[:, :16] * np.sqrt(S[:16])


mu_pre = Ewords[U_docs].mean(1).mean(0)
sd_pre = Ewords[U_docs].mean(1).std(0)


def features_pre(docs):
    """Average word vector, standardised with unlabelled-corpus statistics."""
    return (Ewords[docs].mean(1) - mu_pre) / sd_pre


def fit_logreg(X, y, lam=1e-2, iters=60):
    X = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X.shape[1])
    for _ in range(iters):                       # Newton's method
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + lam * np.r_[w[:-1], 0]
        Hm = (X * (p * (1 - p))[:, None]).T @ X / len(y) + lam * np.diag(np.r_[np.ones(len(w) - 1), 1e-6])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def acc(w, X, y):
    X = np.hstack([X, np.ones((len(X), 1))])
    return np.mean(((X @ w) > 0) == (y == 1))


te_docs, te_y = reviews(4000, rng)
Xte_bow, Xte_pre = counts(te_docs), features_pre(te_docs)
pool_docs, pool_y = reviews(6000, rng)
Xp_bow, Xp_pre = counts(pool_docs), features_pre(pool_docs)

Ns = 2 ** np.arange(2, 11)
R = 40
res = {"bow": np.zeros((len(Ns), R)), "pre": np.zeros((len(Ns), R))}
for a, N in enumerate(Ns):
    for r in range(R):
        while True:
            ii = rng.choice(len(pool_y), N, replace=False)
            if 0 < pool_y[ii].sum() < N:
                break
        res["bow"][a, r] = acc(fit_logreg(Xp_bow[ii], pool_y[ii]), Xte_bow, te_y)
        res["pre"][a, r] = acc(fit_logreg(Xp_pre[ii], pool_y[ii]), Xte_pre, te_y)
    print(N, res["bow"][a].mean().round(3), res["pre"][a].mean().round(3))

# ---------------- figure
fig, ax = lm.figure("text", aspect=0.6)
for key, col, lab in [("bow", lm.CORAL, "from scratch\n(word counts)"),
                      ("pre", lm.ACCENT, "pretrained word vectors\n+ a small classifier")]:
    m = res[key].mean(1)
    lo, hi = np.percentile(res[key], [10, 90], axis=1)
    ax.fill_between(Ns, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(Ns, m, "-o", color=col, ms=3.2)
ax.set_xscale("log", base=2)
ax.set_xticks(Ns)
ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel("number of labelled reviews, $N$")
ax.set_ylabel("test accuracy")
ax.set_ylim(0.45, 1.01)
ax.axhline(0.5, color=lm.GRAY, lw=0.6, ls=":")
ax.text(1024, 0.505, "guessing", color=lm.GRAY, fontsize=7.5, ha="right", va="bottom")
mb, mp = res["bow"].mean(1), res["pre"].mean(1)
ax.text(3.7, 1.0, "pretrained word vectors\n+ a small classifier", color=lm.ACCENT,
        fontsize=8, ha="left", va="top", linespacing=1.0)
ax.text(300, 0.875, "from scratch\n(word counts)", color=lm.CORAL, fontsize=8,
        ha="left", va="top", linespacing=1.0)


def reach(m, level=0.9):
    """N (log-interpolated) at which mean accuracy first reaches `level`."""
    j = int(np.argmax(m >= level))
    f = (level - m[j - 1]) / (m[j] - m[j - 1])
    return 2 ** (np.log2(Ns[j - 1]) + f)


n_pre, n_bow = reach(mp), reach(mb)
print("90%% reached at N = %.1f (pretrained), %.1f (scratch)" % (n_pre, n_bow))
ax.annotate("", xy=(n_bow, 0.9), xytext=(n_pre, 0.9),
            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.8, shrinkA=1, shrinkB=1))
ax.text(n_pre * 1.04, 0.894, "%.0f$\\times$ the\nlabels" % (n_bow / n_pre),
        fontsize=7.5, ha="left", va="top", color=lm.INK, linespacing=1.0)
lm.save(fig, __file__, "ch08_pretrain")
