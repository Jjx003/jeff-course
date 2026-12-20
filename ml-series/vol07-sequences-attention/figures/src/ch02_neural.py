"""Chapter 2: a small Bengio-style neural language model trained on Opticks.

Architecture (Bengio et al. 2003, without the direct input-output connections):
  x = [C[w_{t-3}]; C[w_{t-2}]; C[w_{t-1}]]   (3 x 30 = 90 numbers)
  h = tanh(W x + b)                           (80 hidden units, dropout 0.3)
  p = softmax(U h + c)                        (over the 2,476-word vocabulary)
Trained with Adam on the training split (minibatches of 256) for 6 epochs; the
checkpoint with the best validation perplexity is kept (early stopping).

Produces
  ch02_nplm_train.pdf  training/validation perplexity during training, with the
                       Kneser-Ney 4-gram and the 50/50-ish mixture for reference.
  ch02_embed.pdf       (a) cosine similarities between the learned vectors of four word groups;
                       (b) nearest neighbours (cosine) of some words.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch02_corpus import split, vocab, unkify, NGramLM, BOS, EOS

lm.setup(accent="7B241C")
T0 = time.time()
tr, va, te = split()
V = vocab(tr)
tr, va, te = (unkify(x, V) for x in (tr, va, te))
words = sorted(V) + [BOS]               # BOS can appear in the input, never predicted
idx = {w: i for i, w in enumerate(words)}
Vn, CTX, D, H, DROP, LR, B, EPOCHS = len(V), 3, 30, 80, 0.3, 3e-3, 256, 6


def data(S):
    X, Y = [], []
    for s in S:
        t = [BOS] * CTX + s + [EOS]
        for i in range(CTX, len(t)):
            X.append([idx[w] for w in t[i - CTX:i]])
            Y.append(idx[t[i]])
    return np.array(X), np.array(Y)


Xtr, Ytr = data(tr)
Xva, Yva = data(va)
Xte, Yte = data(te)
rng = np.random.default_rng(0)
P = {"C": rng.normal(0, 0.1, (len(words), D)),
     "W": rng.normal(0, 1 / np.sqrt(CTX * D), (CTX * D, H)), "b": np.zeros(H),
     "U": rng.normal(0, 1 / np.sqrt(H), (H, Vn)), "c": np.zeros(Vn)}
P = {k: v.astype(np.float32) for k, v in P.items()}
M1 = {k: np.zeros_like(v) for k, v in P.items()}
M2 = {k: np.zeros_like(v) for k, v in P.items()}


def probs(X, Q):
    h = np.tanh(Q["C"][X].reshape(len(X), -1) @ Q["W"] + Q["b"])
    y = h @ Q["U"] + Q["c"]
    y -= y.max(1, keepdims=True)
    p = np.exp(y)
    return p / p.sum(1, keepdims=True)


def p_true(X, Y, Q):
    out = [probs(X[i:i + 4096], Q)[np.arange(len(X[i:i + 4096])), Y[i:i + 4096]]
           for i in range(0, len(X), 4096)]
    return np.concatenate(out)


def ppl(X, Y, Q):
    return float(np.exp(-np.log(p_true(X, Y, Q)).mean()))


sub = rng.choice(len(Xtr), 20000, replace=False)      # training perplexity on a fixed subset
hist, best, step = [], (np.inf, None), 0
nb = int(np.ceil(len(Xtr) / B))
for ep in range(EPOCHS):
    perm = rng.permutation(len(Xtr))
    for j in range(nb):
        b = perm[j * B:(j + 1) * B]
        X, Y = Xtr[b], Ytr[b]
        e = P["C"][X].reshape(len(b), -1)
        h = np.tanh(e @ P["W"] + P["b"])
        m = (rng.random(h.shape) > DROP).astype(np.float32) / (1 - DROP)
        hd = h * m
        y = hd @ P["U"] + P["c"]
        y -= y.max(1, keepdims=True)
        g = np.exp(y)
        g /= g.sum(1, keepdims=True)
        g[np.arange(len(b)), Y] -= 1           # d loss / d logits = p - onehot
        g /= len(b)
        G = {"U": hd.T @ g, "c": g.sum(0)}
        dh = (g @ P["U"].T) * m * (1 - h * h)
        G["W"], G["b"] = e.T @ dh, dh.sum(0)
        GC = np.zeros_like(P["C"])
        np.add.at(GC, X, (dh @ P["W"].T).reshape(len(b), CTX, D))
        G["C"] = GC
        step += 1
        for k in P:                              # Adam
            M1[k] = 0.9 * M1[k] + 0.1 * G[k]
            M2[k] = 0.999 * M2[k] + 0.001 * G[k] ** 2
            P[k] -= LR * (M1[k] / (1 - 0.9 ** step)) / (np.sqrt(M2[k] / (1 - 0.999 ** step)) + 1e-8)
        if (j + 1) % (nb // 4) == 0 or j == nb - 1:
            t, v = ppl(Xtr[sub], Ytr[sub], P), ppl(Xva, Yva, P)
            hist.append((ep + (j + 1) / nb, t, v))
            if v < best[0]:
                best = (v, {k: x.copy() for k, x in P.items()}, ep + (j + 1) / nb)
    print(f"epoch {ep+1}: train {hist[-1][1]:.1f} val {hist[-1][2]:.1f} ({time.time()-T0:.0f}s)", flush=True)

Q = best[1]
kn = NGramLM(4, tr, V, "kn", 0.85)


def kn_p(S):
    out = []
    for s in S:
        t = [BOS] * 3 + s + [EOS]
        out += [kn.prob(t[i], t[i - 3:i]) for i in range(3, len(t))]
    return np.array(out)


kva, kte = kn_p(va), kn_p(te)
nva, nte = p_true(Xva, Yva, Q), p_true(Xte, Yte, Q)
lams = np.linspace(0, 1, 21)
mix_va = [np.exp(-np.log(l * kva + (1 - l) * nva).mean()) for l in lams]
lam = lams[int(np.argmin(mix_va))]
res = {"kn_val": np.exp(-np.log(kva).mean()), "kn_test": np.exp(-np.log(kte).mean()),
       "nn_val": best[0], "nn_test": np.exp(-np.log(nte).mean()), "lambda": lam,
       "mix_val": min(mix_va), "mix_test": np.exp(-np.log(lam * kte + (1 - lam) * nte).mean()),
       "best_epoch": best[2]}
for k, v in res.items():
    print(f"{k:10s} {v:.2f}")
nparams = sum(v.size for v in P.values())
print("parameters", nparams, {k: v.shape for k, v in P.items()})

# ---------------- training curves ----------------
fig, ax = lm.figure("text", aspect=0.58)
hx = np.array(hist)
ax.plot(hx[:, 0], hx[:, 1], color=lm.GRAY, lw=1.6)
ax.plot(hx[:, 0], hx[:, 2], color=lm.ACCENT, lw=2)
ax.axhline(res["kn_val"], color=lm.BLUE, ls="--", lw=1.1)
ax.axhline(res["mix_val"], color=lm.PURPLE, ls=":", lw=1.4)
ax.text(hx[-1, 0] + 0.12, hx[-1, 1], "neural,\ntraining text", color="#6B7078", ha="left", va="center", fontsize=8)
ax.text(3.1, 93, "neural, validation text", color=lm.ACCENT, ha="left", va="bottom", fontsize=8)
ax.text(0.08, res["kn_val"] + 1.5, f"Kneser–Ney 4-gram ({res['kn_val']:.0f})", color=lm.BLUE, fontsize=8, va="bottom")
ax.text(0.08, res["mix_val"] - 2, f"mixture of the two ({res['mix_val']:.0f})", color=lm.PURPLE, fontsize=8, va="top")
ax.plot(best[2], best[0], "o", color=lm.ACCENT, ms=5)
lm.annotate(ax, f"best: {best[0]:.0f}", (best[2], best[0]), (best[2] - 1.0, best[0] + 32), color=lm.ACCENT)
ax.set_xlabel("epochs (passes through the training text)")
ax.set_ylabel("perplexity")
ax.set_ylim(30, 200)
ax.set_xlim(0, EPOCHS + 1.25)
ax.set_xticks(range(EPOCHS + 1))
ax.spines["bottom"].set_bounds(0, EPOCHS)
lm.save(fig, __file__, "ch02_nplm_train")

# ---------------- embeddings ----------------
groups = {"colours": (["red", "orange", "yellow", "green", "blue", "indigo", "violet"], lm.CORAL),
          "numbers": (["two", "three", "four", "five", "six", "twelve"], lm.BLUE),
          "comparatives": (["greater", "less", "bigger", "darker", "brighter", "smaller"], lm.GREEN),
          "pronouns": (["i", "he", "we", "you", "they"], lm.PURPLE)}
C = Q["C"]
sel = [(w, g, col) for g, (ws, col) in groups.items() for w in ws if w in idx]
Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
probe = ["red", "three", "greater", "water", "he", "reflected", "prism", "inch", "seen", "light", "thick"]
show = ["red", "three", "greater", "he", "reflected", "water"]
nbrs = {}
for w in probe:
    s = Cn @ Cn[idx[w]]
    s[idx[w]] = -9
    nbrs[w] = [words[i] for i in np.argsort(-s)[:5]]
    print(w, nbrs[w])

fig, (a1, a2) = lm.figure("wide", aspect=0.56, ncols=2, gridspec_kw={"width_ratios": [1.35, 1]})
fig.subplots_adjust(wspace=0.12)
names = [w for w, _, _ in sel]
En = np.array([Cn[idx[w]] for w in names])
Sim = En @ En.T
im = a1.imshow(Sim, cmap=lm.cmap("diverging"), vmin=-1, vmax=1)
a1.set_xticks(range(len(names)))
a1.set_yticks(range(len(names)))
a1.set_xticklabels(names, rotation=90, fontsize=7.5)
a1.set_yticklabels(names, fontsize=7.5)
for t, (_, _, col) in zip(a1.get_xticklabels(), sel):
    t.set_color(col)
for t, (_, _, col) in zip(a1.get_yticklabels(), sel):
    t.set_color(col)
a1.tick_params(length=0)
for sp in a1.spines.values():
    sp.set_visible(False)
k0 = 0
for g, (ws, col) in groups.items():
    k = sum(1 for w in names if w in ws)
    a1.add_patch(lm.plt.Rectangle((k0 - 0.5, k0 - 0.5), k, k, fill=False, ec=col, lw=1.2))
    k0 += k
cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02, ticks=[-1, 0, 1])
cb.ax.tick_params(labelsize=7)
cb.outline.set_visible(False)
a1.set_title("(a) cosine similarity of learned vectors", loc="left")
off = np.ones_like(Sim, bool)
k0 = 0
for g, (ws, col) in groups.items():
    k = sum(1 for w in names if w in ws)
    print(g, "mean within", (Sim[k0:k0+k, k0:k0+k].sum() - k) / (k * k - k))
    off[k0:k0+k, k0:k0+k] = False
    k0 += k
print("mean between", Sim[off].mean())
a2.axis("off")
a2.set_title("(b) nearest neighbours (cosine similarity)", loc="left")
yy = 0.93
for w in show:
    a2.text(0.04, yy, w, fontsize=8.6, color=lm.ACCENT, fontweight="bold", transform=a2.transAxes)
    a2.text(0.10, yy - 0.065, ", ".join(nbrs[w]), fontsize=8.2, style="italic", color=lm.INK, transform=a2.transAxes)
    yy -= 0.158
lm.save(fig, __file__, "ch02_embed")
print(f"total {time.time()-T0:.0f}s")
