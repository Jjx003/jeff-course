"""Chapter 6: one head versus several, on a toy retrieval task (synthetic data).

Each input is 8 random digits followed by a query token '?'. From the '?'
position the model must output the 2nd, 4th, 6th and 8th digits. A token's
vector is a one-hot code for its symbol concatenated with a one-hot code for
its position. The model is a single attention layer read out at '?' only:
  q = x_? W_Q, K = X W_K, V = X W_V, z = softmax(K q / sqrt(d_k))^T V (per head),
  logits = concat(z) W + b, four 10-way softmaxes, cross-entropy loss.
Both models have the same total width (16): one head with d_k = 16, or four
heads with d_k = 4. Hand-derived gradients, Adam, batch 128, seeded.

  ch06_heads.pdf  (a) validation loss during training;
                  (b) one head's weights from '?' on five test inputs;
                  (c) each of four heads' average weight from '?'.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

NV, L = 10, 9                      # digits 0-9; 8 digits + '?'
POS = (1, 3, 5, 7)                 # zero-based positions to retrieve
D = NV + 1 + L                     # one-hot symbol (11) + one-hot position (9)
R = len(POS)


def batch(rng, B):
    dig = rng.integers(0, NV, (B, L - 1))
    tok = np.concatenate([dig, np.full((B, 1), NV)], 1)
    X = np.zeros((B, L, D))
    X[np.arange(B)[:, None], np.arange(L)[None], tok] = 1
    X[:, np.arange(L), NV + 1 + np.arange(L)] = 1
    return X, dig[:, list(POS)], dig


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def init(rng, H, dk):
    P = {n: rng.normal(0, 0.3, (H, D, dk)) for n in "QKV"}
    P["W"] = rng.normal(0, 0.3, (H * dk, NV * R))
    P["b"] = np.zeros(NV * R)
    return P


def forward(P, X):
    H, _, dk = P["Q"].shape
    q = np.einsum("bd,hdk->bhk", X[:, -1], P["Q"])
    K = np.einsum("bld,hdk->bhlk", X, P["K"])
    V = np.einsum("bld,hdk->bhlk", X, P["V"])
    a = softmax(np.einsum("bhlk,bhk->bhl", K, q) / np.sqrt(dk))
    z = np.einsum("bhl,bhlk->bhk", a, V)
    zc = z.reshape(len(X), -1)
    return dict(q=q, K=K, V=V, a=a, zc=zc, lg=zc @ P["W"] + P["b"])


def loss_grad(P, X, Y):
    B = len(X)
    H, _, dk = P["Q"].shape
    c = forward(P, X)
    p = softmax(c["lg"].reshape(B, R, NV))
    ix = (np.arange(B)[:, None], np.arange(R)[None], Y)
    loss = -np.log(p[ix]).sum(1).mean()
    g = p.copy()
    g[ix] -= 1
    dlg = g.reshape(B, -1) / B
    G = {"W": c["zc"].T @ dlg, "b": dlg.sum(0)}
    dz = (dlg @ P["W"].T).reshape(B, H, dk)
    da = np.einsum("bhk,bhlk->bhl", dz, c["V"])
    dV = np.einsum("bhl,bhk->bhlk", c["a"], dz)
    ds = c["a"] * (da - (da * c["a"]).sum(-1, keepdims=True))      # softmax backward
    dq = np.einsum("bhl,bhlk->bhk", ds, c["K"]) / np.sqrt(dk)
    dK = np.einsum("bhl,bhk->bhlk", ds, c["q"]) / np.sqrt(dk)
    G["Q"] = np.einsum("bd,bhk->hdk", X[:, -1], dq)
    G["K"] = np.einsum("bld,bhlk->hdk", X, dK)
    G["V"] = np.einsum("bld,bhlk->hdk", X, dV)
    acc = (p.argmax(-1) == Y).all(1).mean()
    return loss, G, acc


def train(H, dk, seed, steps=3000, B=128, lr=0.01):
    rng = np.random.default_rng(seed)
    P = init(rng, H, dk)
    m = {k: 0 * v for k, v in P.items()}
    s = {k: 0 * v for k, v in P.items()}
    Xv, Yv, _ = batch(np.random.default_rng(99), 1000)
    hist = []
    for t in range(1, steps + 1):
        X, Y, _ = batch(rng, B)
        _, G, _ = loss_grad(P, X, Y)
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            s[k] = 0.999 * s[k] + 0.001 * G[k] ** 2
            P[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
        if t % 50 == 0 or t == 1:
            lv, _, acc = loss_grad(P, Xv, Yv)
            hist.append((t, lv, acc))
    return P, np.array(hist)


# quick gradient check on a tiny batch
_rng = np.random.default_rng(0)
_P = init(_rng, 2, 3)
_X, _Y, _ = batch(_rng, 4)
_l0, _G, _ = loss_grad(_P, _X, _Y)
for n, idx in [("Q", (1, 10, 2)), ("K", (0, 3, 1)), ("V", (1, 12, 0))]:
    _P[n][idx] += 1e-6
    _l1, _, _ = loss_grad(_P, _X, _Y)
    _P[n][idx] -= 1e-6
    assert abs((_l1 - _l0) / 1e-6 - _G[n][idx]) < 1e-4, n

P1, h1 = train(1, 16, seed=0)
P4, h4 = train(4, 4, seed=0)
for name, h in [("1 head", h1), ("4 heads", h4)]:
    for t in (500, 1000, 3000):
        r = h[h[:, 0] == t][0]
        print(f"{name}: step {t}: val loss {r[1]:.3f}, all-four-correct {r[2]:.3f}")

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.42)
a1 = fig.add_subplot(gs[0])
a1.plot(h1[:, 0], h1[:, 1], color=lm.CORAL, lw=1.5)
a1.plot(h4[:, 0], h4[:, 1], color=lm.ACCENT, lw=1.5)
a1.set_yscale("log")
a1.set_xlabel("training step")
a1.set_ylabel("validation loss (nats)")
a1.set_xticks([0, 1000, 2000, 3000])
a1.text(1700, 0.75, "one head\n" + r"($d_k=16$)", color=lm.CORAL, fontsize=8)
a1.text(1500, 0.012, "four heads\n" + r"($d_k=4$ each)", color=lm.ACCENT, fontsize=8)
a1.set_title("(a) same width, different split", loc="left", fontsize=8.5)

# (b) one head on five test inputs
Xt, Yt, dig = batch(np.random.default_rng(7), 5)
A1 = forward(P1, Xt)["a"][:, 0]
a2 = fig.add_subplot(gs[1])
a2.imshow(A1, cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto")
for i in range(5):
    for j in range(L):
        t = str(dig[i, j]) if j < L - 1 else "?"
        a2.text(j, i, t, ha="center", va="center", fontsize=7.5,
                color="white" if A1[i, j] > 0.5 else lm.INK)
a2.set_title("(b) one head, five inputs", loc="left", fontsize=8.5)
a2.set_yticks([])
print("one head weights:\n", A1.round(2))

# (c) four heads, average weight over 2000 inputs
Xa, _, _ = batch(np.random.default_rng(8), 2000)
A4 = forward(P4, Xa)["a"].mean(0)
order = np.argsort([np.argmax(r) for r in A4])
A4 = A4[order]
a3 = fig.add_subplot(gs[2])
a3.imshow(A4, cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto")
a3.set_yticks(range(4))
a3.set_yticklabels([f"head {k + 1}" for k in range(4)], fontsize=7.5)
for i in range(4):
    for j in range(L):
        if A4[i, j] > 0.2:
            a3.text(j, i, f"{A4[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                    color="white" if A4[i, j] > 0.5 else lm.INK)
a3.set_title("(c) four heads, averaged", loc="left", fontsize=8.5)
print("four heads mean weights:\n", A4.round(2))
for ax in (a2, a3):
    ax.set_xticks(range(L))
    ax.set_xticklabels([str(k + 1) for k in range(L - 1)] + ["?"], fontsize=7.5)
    ax.set_xlabel("position attended to", fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for p in POS:
        ax.add_patch(plt.Rectangle((p - 0.5, -0.5), 1, ax.get_ylim()[0] + 0.5, fill=False,
                                   ec=lm.GOLD, lw=1.0))
lm.save(fig, __file__, "ch06_heads")
