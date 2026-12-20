"""Chapter 8: activation patching on the toy model, following information
through the induction circuit.

Clean input: 12 distinct random tokens, then the same 12 again (as in the
attention figure).  Corrupted input: the same, except that the token at
position 4 (in the first copy) is replaced by a token that does not occur in
the sequence.  At position 16 the current token is the one that used to sit at
position 4, so the clean model can predict the token at position 17 (= the
token at position 5) by induction, and the corrupted model cannot.

Metric: log-probability of the correct token at position 16.  For every layer
boundary (after the embedding, after attention layer 1, after attention
layer 2) and every position s <= 16, we run the corrupted input but overwrite
the residual stream at (layer, s) with its clean value, and report the
fraction of the clean-minus-corrupted gap that this single patch restores
(averaged over 500 sequences before taking the ratio)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch08_toylib as tl

lm.setup(accent="4A235A")
A = lm.ACCENT
p, log, snaps = tl.load()
half, B, POS, TGT = 12, 500, 4, 16


def run(x, patch=None):
    """Forward pass returning the residual streams [X0, X1, X2] and log-probs.
    patch = (layer, s, clean_streams): overwrite stream `layer` at position s."""
    Tn = x.shape[1]
    X = p["E"][x] + p["P"][:Tn]
    mask = np.triu(np.full((Tn, Tn), -1e9), 1)
    streams = []
    for l in range(tl.L + 1):
        if patch is not None and patch[0] == l:
            X = X.copy()
            X[:, patch[1]] = patch[2][l][:, patch[1]]
        streams.append(X)
        if l == tl.L:
            break
        add = np.zeros_like(X)
        for r in range(tl.H):
            Q, K, Vv = (X @ p[f"W{m}{l}{r}"] for m in "qkv")
            Am = tl._softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(tl.DH) + mask)
            add = add + Am @ Vv @ p[f"Wo{l}{r}"]
        X = X + add
    lg = X @ p["Wu"]
    lg = lg - lg.max(-1, keepdims=True)
    return streams, lg - np.log(np.exp(lg).sum(-1, keepdims=True))


rng = np.random.default_rng(11)
clean = tl.repeated_random(rng, B, half)
corr = clean.copy()
for b in range(B):                     # replace position 4 by an unused token
    unused = np.setdiff1d(np.arange(tl.V), clean[b])
    corr[b, POS] = rng.choice(unused)
y = clean[:, TGT + 1]
metric = lambda lp: np.take_along_axis(lp[:, TGT], y[:, None], 1).mean()
cs, lp_clean = run(clean)
_, lp_corr = run(corr)
m_clean, m_corr = metric(lp_clean), metric(lp_corr)
print("clean log p %.2f (p=%.2f)  corrupted log p %.2f (p=%.2f)"
      % (m_clean, np.exp(lp_clean[:, TGT][np.arange(B), y]).mean(),
         m_corr, np.exp(lp_corr[:, TGT][np.arange(B), y]).mean()))
R = np.zeros((tl.L + 1, TGT + 1))
for l in range(tl.L + 1):
    for s in range(TGT + 1):
        _, lp = run(corr, patch=(l, s, cs))
        R[l, s] = (metric(lp) - m_corr) / (m_clean - m_corr)
np.set_printoptions(precision=2, suppress=True)
print(R)

fig, ax = lm.figure("text", aspect=0.36)
im = ax.imshow(R, cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
ax.set_yticks(range(3))
ax.set_yticklabels(["after embedding", "after layer 1", "after layer 2"], fontsize=8)
ax.set_xticks(range(TGT + 1))
ax.set_xticklabels([str(s) for s in range(TGT + 1)], fontsize=7)
ax.set_xlabel("position whose residual stream is patched")
ax.tick_params(length=0, pad=2)
for sp in ax.spines.values():
    sp.set_visible(False)
for l in range(3):
    for s in range(TGT + 1):
        if R[l, s] > 0.3:
            ax.text(s, l, f"{R[l, s]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if R[l, s] > 0.6 else lm.INK)
ax.text(POS, -0.75, "corrupted\ntoken", ha="center", va="bottom", fontsize=7, color=lm.CORAL)
arrow = dict(arrowstyle="-|>", lw=0.9, color=lm.CORAL, shrinkA=6, shrinkB=6,
             connectionstyle="arc3,rad=0.25")
ax.annotate("", xy=(POS + 1, 1), xytext=(POS, 0), arrowprops=arrow)
ax.annotate("", xy=(TGT, 2), xytext=(POS + 1, 1), arrowprops=dict(arrow, connectionstyle="arc3,rad=0.08"))
ax.text(POS + 1.55, 0.35, "head 1.1 moves it\none position on", fontsize=7, color=lm.CORAL, va="center")
ax.text(10.2, 1.25, "the induction heads\ncopy it to the query", fontsize=7, color=lm.CORAL, va="center")
ax.text(TGT, -0.75, "prediction\nmade here", ha="center", va="bottom", fontsize=7, color=A)
ax.set_ylim(2.5, -0.5)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("fraction restored", fontsize=7.5)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch08_patching")
