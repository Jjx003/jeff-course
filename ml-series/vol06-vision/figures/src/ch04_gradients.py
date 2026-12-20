"""Chapter 4: gradients in deep plain vs residual networks, at initialisation.

ch04_gradnorm.pdf: the toy networks of ch04_training.py (width 24, batch norm,
56 weight layers = 27 two-layer blocks), one minibatch of 128 spiral points.
We record the norm of dLoss/d(block input) for every block, normalise by the
value at the top block, and take the geometric mean over 5 random inits.
(Measuring at block inputs means every curve has already passed through the
top block's final ReLU, so the zero-init-gamma curve is exactly flat.)

ch04_shattered.pdf: following Balduzzi et al. (2017), networks with a single
input x and a single output f(x), width 200, ReLU, He initialisation, small
random biases (sd 0.1), no batch norm. We plot df/dx on a fine grid of x.
Residual branches have their second weight matrix scaled by 1/5 at init so
that 25 blocks do not blow up the signal (see the chapter's whybox).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

# ------------------------------------------------------------------ (1) gradient norms
def bn_fwd(x, g):
    mu, var = x.mean(0), x.var(0); istd = 1 / np.sqrt(var + 1e-5); xh = (x - mu) * istd
    return g * xh, (xh, istd, g)

def bn_bwd(gy, cache):
    xh, istd, g = cache; n = gy.shape[0]; gx = gy * g
    return istd / n * (n * gx - gx.sum(0) - xh * (gx * xh).sum(0))

def spirals(n, rng, k=3, noise=0.08, turns=2.0):
    X, Y = [], []
    for c in range(k):
        t = np.sqrt(rng.uniform(0, 1, n)) * turns * 2 * np.pi; r = t / (turns * 2 * np.pi)
        a = t + 2 * np.pi * c / k
        X.append(2 * np.c_[r * np.cos(a), r * np.sin(a)] + noise * rng.normal(size=(n, 2)) * r[:, None])
        Y.append(np.full(n, c))
    return np.vstack(X), np.concatenate(Y)

def block_grad_norms(nblocks, residual, gamma_last, seed, X, Y, width=24):
    rng = np.random.default_rng(seed)
    he = lambda a, b: rng.normal(0, np.sqrt(2 / a), (a, b))
    W0 = he(2, width); Ws = [(he(width, width), he(width, width)) for _ in range(nblocks)]
    Wout = rng.normal(0, np.sqrt(1 / width), (width, 3))
    g1, g2 = np.ones(width), np.full(width, gamma_last)
    # forward
    a, c0 = bn_fwd(X @ W0, g1); h = np.maximum(a, 0); caches = []
    for W1, W2 in Ws:
        z1, c1 = bn_fwd(h @ W1, g1); r = np.maximum(z1, 0)
        z2, c2 = bn_fwd(r @ W2, g2)
        s = h + z2 if residual else z2
        caches.append((h, z1, r, c1, c2, s)); h = np.maximum(s, 0)
    logits = h @ Wout
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    gl = p.copy(); gl[np.arange(len(Y)), Y] -= 1; gl /= len(Y)
    # backward, recording |dL/d(block input)|
    gh = gl @ Wout.T; norms = []
    for (W1, W2), (hin, z1, r, c1, c2, s) in zip(Ws[::-1], caches[::-1]):
        gs = gh * (s > 0)
        gz1 = (bn_bwd(gs, c2) @ W2.T) * (z1 > 0)
        gh = bn_bwd(gz1, c1) @ W1.T + (gs if residual else 0)
        norms.append(np.linalg.norm(gh))
    return np.array(norms[::-1])

X, Y = spirals(300, np.random.default_rng(1))
idx = np.random.default_rng(3).integers(0, len(Y), 128)
NB = 27
cases = [("plain", False, 1.0, lm.GRAY), ("residual", True, 1.0, lm.BLUE),
         ("residual, zero-init gamma", True, 0.0, lm.ACCENT)]
fig, ax = lm.figure("text", aspect=0.5)
blocks = np.arange(1, NB + 1)
for name, res, gam, col in cases:
    ns = np.array([block_grad_norms(NB, res, gam, s, X[idx], Y[idx]) for s in range(5)])
    rel = np.exp(np.log(ns / ns[:, -1:]).mean(0))
    print(f"{name:45s} bottom/top = {rel[0]:.3g}")
    ax.plot(blocks, rel, color=col, lw=1.8, marker="o", ms=2.4)
lab = {"plain": (6.0, 4e4, "plain"), "residual": (2.2, 300, "residual"),
       "z": (1.0, 0.33, "residual, last $\\gamma$ in each block set to 0")}
for key, col in (("plain", lm.GRAY), ("residual", lm.BLUE), ("z", lm.ACCENT)):
    x0, y0, t = lab[key]; ax.text(x0, y0, t, fontsize=7.5, color=col, ha="left", va="center")
ax.set_yscale("log"); ax.set_xlim(0, NB + 0.8); ax.set_ylim(0.2, 2e5)
ax.set_xticks([1, 9, 18, 27])
ax.set_xlabel("block (input end $\\rightarrow$ output end)")
ax.set_ylabel("gradient size at block input\n(relative to top block)")

lm.save(fig, __file__, "ch04_gradnorm")

# ------------------------------------------------------------------ (2) shattered gradients
xs = np.linspace(-2, 2, 1200)

def dfdx(nlayers, residual, width=200, seed=0, sb=0.1, alpha=0.2):
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0, 1, (1, width)); b0 = rng.normal(0, 1, width)   # spread first-layer kinks over the range
    a = xs[:, None] @ W0 + b0; h = np.maximum(a, 0); dh = (a > 0) * W0   # d h / d x
    nblocks = nlayers // 2 if residual else nlayers
    for _ in range(nblocks):
        if residual:
            W1 = rng.normal(0, np.sqrt(2 / width), (width, width)); b1 = rng.normal(0, sb, width)
            W2 = alpha * rng.normal(0, np.sqrt(2 / width), (width, width))
            z = h @ W1 + b1; m = z > 0
            h = h + (z * m) @ W2; dh = dh + ((dh @ W1) * m) @ W2
        else:
            W = rng.normal(0, np.sqrt(2 / width), (width, width)); b = rng.normal(0, sb, width)
            z = h @ W + b; m = z > 0
            h = z * m; dh = (dh @ W) * m
    w = rng.normal(0, np.sqrt(1 / width), width)
    return dh @ w

def corr(g, k):
    g = g - g.mean(); return (g[:-k] * g[k:]).mean() / g.var()

panels = [("(a) 2 layers, plain", 1, False, lm.GRAY),
          ("(b) 50 layers, plain", 50, False, lm.CORAL),
          ("(c) 50 layers, residual", 50, True, lm.ACCENT)]
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.6), sharex=True)
for ax, (title, L, res, col) in zip(axes, panels):
    g = dfdx(L, res)
    g = (g - g.mean()) / g.std()
    print(title, "corr at lag 0.05 (15 steps): %.2f" % corr(g, 15))
    ax.plot(xs, g, color=col, lw=0.8)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.axhline(0, color=lm.GRAY, lw=0.4)
    ax.set_xticks([-2, 0, 2]); ax.set_xlabel("input $x$")
axes[0].set_ylabel("$df/dx$ (standardised)")
axes[0].spines["left"].set_visible(True); axes[0].set_yticks([])
fig.subplots_adjust(wspace=0.12)
lm.save(fig, __file__, "ch04_shattered")
