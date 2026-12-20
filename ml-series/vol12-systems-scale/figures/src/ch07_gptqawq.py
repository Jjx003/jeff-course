"""Chapter 7, Section 6: GPTQ and AWQ on a synthetic linear layer.

Synthetic layer (seeded): 128 outputs, 256 inputs, weights N(0, 0.02^2).
Inputs are correlated (16 shared factors plus noise), each input channel has
a log-normal scale, and 4 channels (about 1.5%) are 8 times larger still
(salient channels). Quantisers are fitted on 4,096 calibration tokens and
the relative output error ||(W_hat - W) X|| / ||W X|| is measured on 4,096
fresh tokens. Symmetric integer quantisation, one scale per group of 64.
(a) error against bits: round-to-nearest (RTN) versus GPTQ.
(b) int4: keep 3 input channels (about 1%) of the weights in 16 bits,
    chosen at random, by weight magnitude or by activation magnitude;
    and AWQ's all-int4 rescaling.
(c) AWQ: error against the exponent alpha in s_j = (mean |x_j|)^alpha.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(11)
K, M, T, G = 256, 128, 4096, 64
A = rng.standard_normal((K, 16)) / 4
s = np.exp(rng.normal(0, 0.5, K))
sal = rng.choice(K, 4, replace=False)
s[sal] *= 8


def make_X():
    Z = rng.standard_normal((16, T))
    return s[:, None] * (A @ Z + 0.5 * rng.standard_normal((K, T)))


Xc, Xt = make_X(), make_X()
W = 0.02 * rng.standard_normal((M, K))


def qz(w, scale, bits):
    qm = 2 ** (bits - 1) - 1
    return scale * np.clip(np.round(w / scale), -qm - 1, qm)


def rtn(Wm, bits):
    qm = 2 ** (bits - 1) - 1
    g = Wm.reshape(M, -1, G)
    sc = np.abs(g).max(2, keepdims=True) / qm
    return qz(g, sc, bits).reshape(M, K)


def gptq(Wm, H, bits):
    Wm = Wm.copy(); Q = np.zeros_like(Wm)
    Hd = H + 0.01 * np.mean(np.diag(H)) * np.eye(K)          # dampening
    U = sl.cholesky(np.linalg.inv(Hd), lower=False)           # rows give the updates
    qm = 2 ** (bits - 1) - 1
    for q in range(K):
        if q % G == 0:
            sc = np.abs(Wm[:, q:q + G]).max(1) / qm
        Q[:, q] = qz(Wm[:, q], sc, bits)
        e = (Wm[:, q] - Q[:, q]) / U[q, q]
        Wm[:, q + 1:] -= np.outer(e, U[q, q + 1:])
    return Q


def err(Wh, X=Xt):
    return np.linalg.norm((Wh - W) @ X) / np.linalg.norm(W @ X)


H = Xc @ Xc.T
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.35),
                                    gridspec_kw=dict(width_ratios=[1, 1.15, 1], wspace=0.42))
bits = np.arange(2, 7)
e_r = [err(rtn(W, b)) for b in bits]
e_g = [err(gptq(W, H, b)) for b in bits]
ax1.plot(bits, e_r, "o-", color=lm.CORAL, ms=3.5)
ax1.plot(bits, e_g, "o-", color=lm.GREEN, ms=3.5)
ax1.text(4.1, e_r[2] * 1.25, "round to\nnearest", color=lm.CORAL, fontsize=7.5)
ax1.text(2.2, e_g[1] * 0.45, "GPTQ", color=lm.GREEN, fontsize=7.5)
ax1.set_yscale("log"); ax1.set_xticks(bits)
ax1.set_xlabel("bits per weight"); ax1.set_ylabel("relative output error")
ax1.set_title("(a) GPTQ vs rounding", loc="left", fontsize=8.5)
print("RTN", np.round(e_r, 4), "GPTQ", np.round(e_g, 4))

# (b) which 1% to protect
Wr = rtn(W, 4)
mx = np.abs(Xc).mean(1)


def protect(cols):
    Wh = Wr.copy(); Wh[:, cols] = W[:, cols]
    return err(Wh)


k = 3
vals = [("none", err(Wr), lm.GRAY),
        ("random 1%", np.mean([protect(rng.choice(K, k, replace=False)) for _ in range(200)]), lm.GRAY),
        ("largest\nweights", protect(np.argsort(-np.abs(W).sum(0))[:k]), lm.GRAY),
        ("largest\nactivations", protect(np.argsort(-mx)[:k]), lm.BLUE)]
alphas = np.linspace(0, 1, 21)
e_awq = []
for a in alphas:
    sv = mx ** a; sv = sv / np.sqrt(sv.max() * sv.min())
    e_awq.append(err(rtn(W * sv[None, :], 4) / sv[None, :]))
ab = alphas[int(np.argmin(e_awq))]
vals.append(("AWQ\n(all int4)", min(e_awq), lm.PURPLE))
vals.append(("GPTQ\n(all int4)", err(gptq(W, H, 4)), lm.GREEN))
for i, (lab, v, col) in enumerate(vals):
    ax2.barh(len(vals) - 1 - i, v, color=col, alpha=0.8, height=0.65)
    ax2.text(v + 0.002, len(vals) - 1 - i, f"{v:.3f}", va="center", fontsize=7)
ax2.set_yticks(range(len(vals)))
ax2.set_yticklabels([v[0] for v in vals][::-1], fontsize=7)
ax2.set_xlim(0, 0.13)
ax2.set_xlabel("relative output error (int4)")
ax2.set_title("(b) keep which 1% in 16 bits?", loc="left", fontsize=8.5)
print([(v[0], round(v[1], 4)) for v in vals])

ax3.plot(alphas, e_awq, color=lm.PURPLE)
ax3.plot(ab, min(e_awq), "o", color=lm.PURPLE, ms=4)
ax3.axhline(err(Wr), color=lm.CORAL, lw=0.9, ls="--")
ax3.text(0.02, err(Wr) * 1.04, "plain rounding", color=lm.CORAL, fontsize=7.3, ha="left", va="bottom")
ax3.text(ab, min(e_awq) * 0.85, f"best $\\alpha={ab:.2f}$", color=lm.PURPLE, fontsize=7.3,
         ha="center", va="top")
ax3.set_ylim(0.05, 0.22)
ax3.set_xlabel("exponent $\\alpha$")
ax3.set_ylabel("relative output error (int4)")
ax3.set_title("(c) AWQ's one knob", loc="left", fontsize=8.5)
print("awq best", ab, min(e_awq))
lm.save(fig, __file__, "ch07_gptqawq")
