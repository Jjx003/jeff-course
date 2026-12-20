"""Chapter 8: why a causal model can generate cheaply and a bidirectional one can't.

(a) Two-layer attention-only Transformers (random weights, d = 16, pre-LN,
    residual connections, 2 heads) read 10 tokens; then an 11th token is
    appended. Bars: how much the top-layer vector at each of the first 10
    positions changes (relative change in norm of the difference). With a causal
    mask the change is exactly zero, so earlier positions' keys and values can
    be cached; without it, every position changes.
(b) Total forward FLOPs to generate n tokens one at a time with a GPT-2-small-
    sized model (d = 768, L = 12), from Chapter 7's per-token cost
    24 d^2 + 4 t d per block:
      causal + cache    : sum_t L (24 d^2 + 4 t d)
      re-encode (bidir.): sum_t L (24 d^2 t + 4 t^2 d)
  ch08_cache.pdf
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

rng = np.random.default_rng(5)
d, H, L, n = 16, 2, 2, 10
W = [{k: rng.normal(0, 1 / np.sqrt(d), (d, d)) for k in "QKVO"} for _ in range(L)]


def ln(X):
    return (X - X.mean(1, keepdims=True)) / np.sqrt(X.var(1, keepdims=True) + 1e-5)


def forward(X, causal):
    X = X.copy()
    nn = len(X)
    for w in W:
        Z = ln(X)
        Q, K, V = Z @ w["Q"], Z @ w["K"], Z @ w["V"]
        out = np.zeros_like(X)
        dk = d // H
        for h in range(H):
            sl = slice(h * dk, (h + 1) * dk)
            S = Q[:, sl] @ K[:, sl].T / np.sqrt(dk)
            if causal:
                S = S + np.triu(np.full((nn, nn), -np.inf), 1)
            A = np.exp(S - S.max(1, keepdims=True))
            A /= A.sum(1, keepdims=True)
            out[:, sl] = A @ V[:, sl]
        X = X + out @ w["O"]
    return X


X = rng.normal(size=(n + 1, d))
change = {}
for causal in (True, False):
    Y10 = forward(X[:n], causal)
    Y11 = forward(X, causal)[:n]
    change[causal] = np.linalg.norm(Y11 - Y10, axis=1) / np.linalg.norm(Y10, axis=1)
    print("causal" if causal else "bidir", np.round(change[causal], 4))

dm, Lm = 768, 12
N = np.arange(1, 2049)
t = N.astype(float)
cache = np.cumsum(Lm * (24 * dm ** 2 + 4 * t * dm))
reenc = np.cumsum(Lm * (24 * dm ** 2 * t + 4 * t ** 2 * dm))
for k in (1, 100, 1024, 2048):
    print(k, "%.3g %.3g ratio %.0f" % (cache[k - 1], reenc[k - 1], reenc[k - 1] / cache[k - 1]))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.32))
pos = np.arange(1, n + 1)
ax.bar(pos - 0.19, change[False], width=0.38, color=lm.CORAL)
ax.bar(pos + 0.19, change[True], width=0.38, color=lm.ACCENT)
ax.plot(pos + 0.19, change[True], "o", color=lm.ACCENT, ms=3.2, clip_on=False, zorder=5)
ax.set_xticks(pos)
ax.set_xlabel("position of an earlier token")
ax.set_ylabel("relative change")
ax.set_title("(a) append token 11: who changes?", loc="left", fontsize=8.5)
ax.text(8.6, change[False].max() * 1.04, "bidirectional", color=lm.CORAL, fontsize=8,
        ha="center", va="bottom")
ax.annotate("causal: every\nchange is exactly 0", xy=(1.19, 0.006),
            xytext=(2.9, change[False].max() * 1.02), color=lm.ACCENT, fontsize=8,
            ha="center", va="bottom", linespacing=1.0,
            arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=0.7, mutation_scale=6,
                            shrinkA=2, shrinkB=2))
ax.set_ylim(0, change[False].max() * 1.32)

bx.loglog(N, reenc, color=lm.CORAL)
bx.loglog(N, cache, color=lm.ACCENT)
bx.set_xlabel("tokens generated, $n$")
bx.set_ylabel("total FLOPs")
bx.set_title("(b) cost of writing $n$ tokens", loc="left", fontsize=8.5)
bx.text(1.4, 2.5e12, "re-encode everything\n(bidirectional)", color=lm.CORAL,
        fontsize=8, ha="left", va="bottom", linespacing=1.0)
bx.text(250, cache[249] / 7, "causal + cache", color=lm.ACCENT, fontsize=8, ha="center",
        va="top")
k = 1024
bx.annotate("", xy=(k, reenc[k - 1]), xytext=(k, cache[k - 1]),
            arrowprops=dict(arrowstyle="<|-|>", color=lm.INK, lw=0.7, mutation_scale=6,
                            shrinkA=1, shrinkB=1))
bx.text(k * 0.85, np.sqrt(reenc[k - 1] * cache[k - 1]), "%.0f$\\times$" % (reenc[k - 1] / cache[k - 1]),
        fontsize=7.5, ha="right", va="center")
bx.set_xlim(1, 2048)
lm.save(fig, __file__, "ch08_cache")
