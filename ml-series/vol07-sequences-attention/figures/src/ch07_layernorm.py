"""Chapter 7: where the layer norm goes (post-LN vs pre-LN), measured.

A small causal Transformer written in NumPy with hand-written backprop
(checked against finite differences): width d = 64, 4 heads, FFN width 256,
ReLU, Xavier-initialised random weights, random tokens from a 128-word
vocabulary, sequences of 32, batch 8, cross-entropy loss on random targets.
Nothing is trained: we look at the network at initialisation, averaged over
seeds.
  ch07_layernorm.pdf  (a) the size of the residual stream after each block
                      (24 blocks); (b) the gradient norm of the last block's
                      FFN output matrix as the depth L grows.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

EPS = 1e-5

def ln_f(x):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    s = np.sqrt(var + EPS); y = (x - mu) / s
    return y, (y, s)
def ln_b(dy, c):
    y, s = c
    return (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)) / s

def attn_f(u, p, H):
    B, n, d = u.shape; dk = d // H
    Q = (u @ p['Wq']).reshape(B, n, H, dk).transpose(0, 2, 1, 3)
    K = (u @ p['Wk']).reshape(B, n, H, dk).transpose(0, 2, 1, 3)
    V = (u @ p['Wv']).reshape(B, n, H, dk).transpose(0, 2, 1, 3)
    S = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(dk)
    S = S + np.triu(np.full((n, n), -1e9), 1)
    S = S - S.max(-1, keepdims=True)
    A = np.exp(S); A /= A.sum(-1, keepdims=True)
    O = (A @ V).transpose(0, 2, 1, 3).reshape(B, n, d)
    return O @ p['Wo'], (u, Q, K, V, A, O)
def attn_b(dout, c, p, H, g):
    u, Q, K, V, A, O = c
    B, n, d = u.shape; dk = d // H
    g['Wo'] = np.einsum('bni,bnj->ij', O, dout)
    dO = (dout @ p['Wo'].T).reshape(B, n, H, dk).transpose(0, 2, 1, 3)
    dA = dO @ V.transpose(0, 1, 3, 2); dV = A.transpose(0, 1, 3, 2) @ dO
    dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(dk)
    dQ = dS @ K; dK = dS.transpose(0, 1, 3, 2) @ Q
    m = lambda X: X.transpose(0, 2, 1, 3).reshape(B, n, d)
    dQ, dK, dV = m(dQ), m(dK), m(dV)
    g['Wq'] = np.einsum('bni,bnj->ij', u, dQ); g['Wk'] = np.einsum('bni,bnj->ij', u, dK)
    g['Wv'] = np.einsum('bni,bnj->ij', u, dV)
    return dQ @ p['Wq'].T + dK @ p['Wk'].T + dV @ p['Wv'].T

def ffn_f(v, p):
    a = v @ p['W1']; h = np.maximum(a, 0)
    return h @ p['W2'], (v, a, h)
def ffn_b(dout, c, p, g):
    v, a, h = c
    g['W2'] = np.einsum('bni,bnj->ij', h, dout)
    da = (dout @ p['W2'].T) * (a > 0)
    g['W1'] = np.einsum('bni,bnj->ij', v, da)
    return da @ p['W1'].T

def init(L, d, dff, V, rng):
    xav = lambda a, b: rng.normal(0, np.sqrt(2 / (a + b)), (a, b))
    layers = [dict(Wq=xav(d, d), Wk=xav(d, d), Wv=xav(d, d), Wo=xav(d, d),
                   W1=xav(d, dff), W2=xav(dff, d)) for _ in range(L)]
    return dict(E=rng.normal(0, 1, (V, d)), U=xav(d, V), layers=layers)

def forward_backward(P, toks, targ, H, pre=True):
    x = P['E'][toks]
    caches = []; norms = [np.linalg.norm(x, axis=-1).mean()]
    for p in P['layers']:
        if pre:
            u, c1 = ln_f(x); a, c2 = attn_f(u, p, H); x1 = x + a
            v, c3 = ln_f(x1); f, c4 = ffn_f(v, p); x = x1 + f
            caches.append((c1, c2, c3, c4))
        else:
            a, c2 = attn_f(x, p, H); y, c1 = ln_f(x + a)
            f, c4 = ffn_f(y, p); x, c3 = ln_f(y + f)
            caches.append((c1, c2, c3, c4))
        norms.append(np.linalg.norm(x, axis=-1).mean())
    if pre: z, cf = ln_f(x)
    else: z = x
    logits = z @ P['U']; logits -= logits.max(-1, keepdims=True)
    pr = np.exp(logits); pr /= pr.sum(-1, keepdims=True)
    B, n = toks.shape
    loss = -np.log(pr[np.arange(B)[:, None], np.arange(n)[None], targ]).mean()
    dl = pr.copy(); dl[np.arange(B)[:, None], np.arange(n)[None], targ] -= 1; dl /= B * n
    G = dict(U=np.einsum('bni,bnj->ij', z, dl), layers=[])
    dz = dl @ P['U'].T
    dx = ln_b(dz, cf) if pre else dz
    for p, (c1, c2, c3, c4) in zip(reversed(P['layers']), reversed(caches)):
        g = {}
        if pre:
            dx1 = dx + ln_b(ffn_b(dx, c4, p, g), c3)
            dx = dx1 + ln_b(attn_b(dx1, c2, p, H, g), c1)
        else:
            ds = ln_b(dx, c3); dy = ds + ffn_b(ds, c4, p, g)
            dr = ln_b(dy, c1); dx = dr + attn_b(dr, c2, p, H, g)
        G['layers'].insert(0, g)
    return loss, G, norms


def check_gradients():
    rng = np.random.default_rng(0)
    for pre in (True, False):
        P = init(3, 8, 16, 11, rng)
        toks, targ = rng.integers(0, 11, (2, 5)), rng.integers(0, 11, (2, 5))
        _, G, _ = forward_backward(P, toks, targ, 2, pre)
        W, h = P['layers'][1]['W1'], 1e-5
        W[1, 2] += h
        lp = forward_backward(P, toks, targ, 2, pre)[0]
        W[1, 2] -= 2 * h
        lmn = forward_backward(P, toks, targ, 2, pre)[0]
        W[1, 2] += h
        fd = (lp - lmn) / (2 * h)
        assert abs(fd - G['layers'][1]['W1'][1, 2]) < 1e-7 * max(1, abs(fd)), (fd, pre)
    print("gradient check passed")


check_gradients()
d, dff, V, H, n, B = 64, 256, 128, 4, 32, 8
# (a) stream norms in a 24-block network
norms = {True: [], False: []}
for seed in range(10):
    rng = np.random.default_rng(seed)
    P = init(24, d, dff, V, rng)
    toks = rng.integers(0, V, (B, n))
    targ = rng.integers(0, V, (B, n))
    for pre in (True, False):
        norms[pre].append(forward_backward(P, toks, targ, H, pre)[2])
norms = {k: np.mean(v, 0) for k, v in norms.items()}
print("stream norm pre:", norms[True].round(1))
print("stream norm post:", norms[False].round(1))
# (b) last-block gradient against depth
Ls = [1, 2, 4, 8, 16, 32, 64]
gl = {True: [], False: []}
for L in Ls:
    for pre in (True, False):
        v = []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            P = init(L, d, dff, V, rng)
            toks = rng.integers(0, V, (B, n))
            targ = rng.integers(0, V, (B, n))
            _, G, _ = forward_backward(P, toks, targ, H, pre)
            v.append(np.linalg.norm(G['layers'][-1]['W2']))
        gl[pre].append(np.mean(v))
    print(L, round(gl[True][-1], 4), round(gl[False][-1], 4))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                             gridspec_kw=dict(wspace=0.32))
ls_ = np.arange(25)
a1.plot(ls_, norms[True], color=lm.ACCENT, marker="o", ms=2.5)
a1.plot(ls_, norms[False], color=lm.BLUE, marker="o", ms=2.5)
a1.text(25.3, norms[True][-1], "pre-LN", color=lm.ACCENT, va="center", fontsize=8.5)
a1.text(25.3, norms[False][-1], "post-LN", color=lm.BLUE, va="center", fontsize=8.5)
lm.annotate(a1, "pinned at $\\sqrt{d}=8$ by the\nLN that ends each block", xy=(16, 8.6),
            xytext=(11.5, 16), color=lm.BLUE)
lm.annotate(a1, "each block adds\nits output to\nthe stream", xy=(8, norms[True][8]),
            xytext=(0.8, 33), color=lm.ACCENT)
a1.set_xlabel("block $\\ell$")
a1.set_ylabel("average $\\|\\mathbf{x}_t\\|$ after block $\\ell$")
a1.set_xlim(0, 31)
a1.set_ylim(0, 45)
a1.set_title("(a) size of the residual stream", loc="left")

Ls = np.array(Ls)
a2.loglog(Ls, gl[True], color=lm.ACCENT, marker="o", ms=3.5)
a2.loglog(Ls, gl[False], color=lm.BLUE, marker="o", ms=3.5)
ref = gl[True][3] * np.sqrt(Ls[3] / Ls)
a2.loglog(Ls, ref, color=lm.GRAY, ls=(0, (3, 2)), lw=1)
a2.text(80, gl[True][-1], "pre-LN", color=lm.ACCENT, va="center", fontsize=8.5)
a2.text(80, gl[False][-1], "post-LN", color=lm.BLUE, va="center", fontsize=8.5)
a2.text(Ls[5] * 0.9, ref[5] * 0.62, "guide: $\\propto 1/\\sqrt{L}$", color=lm.GRAY, fontsize=8, va="top",
        ha="right")
a2.set_xlabel("depth $L$ (number of blocks)")
a2.set_ylabel("gradient norm, last block's $\\mathbf{W}_2$")
a2.set_xlim(0.8, 200)
a2.set_ylim(0.04, 0.8)
a2.set_xticks([1, 4, 16, 64])
a2.set_xticklabels(["1", "4", "16", "64"])
a2.set_yticks([0.05, 0.1, 0.2, 0.4])
a2.set_yticklabels(["0.05", "0.1", "0.2", "0.4"])
a2.minorticks_off()
a2.set_title("(b) gradient at the top, at initialisation", loc="left")
lm.save(fig, __file__, "ch07_layernorm")
