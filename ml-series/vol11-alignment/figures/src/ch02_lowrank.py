"""Ch 2: LoRA on a task whose ideal weight update is (nearly) low-rank.

Synthetic regression standing in for "adapting a pretrained layer": inputs
x ~ N(0, I_64), targets y = (W0 + dW*) x + noise (sd 0.1). The pretrained
W0 is frozen; the ideal update dW* = U diag(s) V^T has singular values
s_i = 2 exp(-i/1.5), so a few directions carry almost everything (we chose
this; the claim that real fine-tuning updates have low intrinsic rank comes
from the papers cited in the text). Full fine-tuning learns a dense 64x64
update; LoRA learns B A with rank r. All trained with Adam (lr 1e-2,
minibatch 32, 4000 steps, cosine-decayed learning rate) on 4,096 fixed training examples.
(a) Excess test loss ||dW - dW*||_F^2 (exact, because the inputs are
whitened) vs step; dotted lines are the Eckart-Young floors
sum_{i>r} s_i^2. (b) Singular values of the update learnt by full FT.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(1)
d = k = 64
U, _ = np.linalg.qr(rng.standard_normal((d, d)))
V, _ = np.linalg.qr(rng.standard_normal((k, k)))
s = 2.0 * np.exp(-np.arange(d) / 1.5)
dWs = U @ np.diag(s) @ V.T
Ntr = 4096
X = rng.standard_normal((Ntr, k))
Y = X @ dWs.T + 0.1 * rng.standard_normal((Ntr, d))   # W0 x cancels: we fit y - W0 x
steps, lr, bs = 4000, 1e-2, 32


class Adam:
    def __init__(self, *shapes):
        self.m = [np.zeros(sh) for sh in shapes]
        self.v = [np.zeros(sh) for sh in shapes]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * self.t / steps))   # cosine decay
        for P, G, m, v in zip(params, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * G
            v *= 0.999; v += 0.001 * G * G
            P -= lr_t * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def train(rank=None, seed=0):
    g = np.random.default_rng(seed)
    if rank is None:
        W = np.zeros((d, k)); opt = Adam(W.shape)
    else:
        A = g.uniform(-1 / np.sqrt(k), 1 / np.sqrt(k), (rank, k))
        B = np.zeros((d, rank)); opt = Adam(A.shape, B.shape)
    hist = []
    for t in range(steps):
        dW = W if rank is None else B @ A
        hist.append(((dW - dWs) ** 2).sum())
        idx = g.integers(0, Ntr, bs)
        x, y = X[idx], Y[idx]
        G = 2 * (x @ dW.T - y).T @ x / bs          # dL/d(dW), shape d x k
        if rank is None:
            opt.step([W], [G])
        else:
            opt.step([A, B], [B.T @ G, G @ A.T])
    dW = W if rank is None else B @ A
    return np.array(hist), dW


ranks = [1, 2, 4, 8]
cols = {1: lm.CORAL, 2: lm.GOLD, 4: lm.GREEN, 8: lm.PURPLE}
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.34))
t = np.arange(1, steps + 1)
for rk in ranks:
    h, _ = train(rk)
    floor = (s[rk:] ** 2).sum()
    a1.plot(t, h, color=cols[rk], lw=1.4)
    a1.axhline(floor, color=cols[rk], lw=0.7, ls=(0, (1, 1.5)))
    params = rk * (d + k)
    a1.text(steps * 1.25, {1: floor * 1.12, 2: floor * 1.12, 4: floor * 1.15, 8: 3.3e-3}[rk], f"$r={rk}$: {params}", color=cols[rk], fontsize=7, va="bottom" if rk < 8 else "center")
    print("rank", rk, "final", h[-50:].mean(), "EY floor", floor)
hf, Wfull = train(None)
a1.plot(t, hf, color=lm.ACCENT, lw=1.6)
a1.text(steps * 1.25, 1.25e-2, va="top", s=f"full: {d*k}", color=lm.ACCENT, fontsize=7)
print("full final", hf[-50:].mean())
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlim(1, steps * 9)
a1.set_xticks([1, 10, 100, 1000])
a1.set_ylim(8e-5, 12)
a1.set_xlabel("training step", fontsize=8)
a1.set_ylabel(r"excess test loss $\Vert\Delta\mathbf{W}-\Delta\mathbf{W}^\star\Vert_F^2$", fontsize=8)
a1.set_title("(a) low ranks stall at their Eckart\u2013Young floors", loc="left", fontsize=8.5)
lm.annotate(a1, "dotted lines: best possible rank-$r$\nerror (Eckart\u2013Young)", xy=(4, (s[4:] ** 2).sum()),
            xytext=(1.3, 1.2e-3), color=lm.GRAY)

sv = np.linalg.svd(Wfull, compute_uv=False)
i = np.arange(1, d + 1)
a2.axvspan(0.5, 4.5, color=lm.GREEN, alpha=0.12, lw=0)
a2.text(6, 1.6, "kept by $r=4$", ha="left", fontsize=7, color=lm.GREEN, va="center")
a2.semilogy(i, s, color=lm.GRAY, lw=1.0, ls=(0, (2, 1.5)))
a2.semilogy(i, sv, "o", color=lm.ACCENT, ms=2.6)
a2.text(19, 1.5e-3, "ideal update\n(dashed)", fontsize=7, color=lm.GRAY)
a2.text(13, 0.12, "learnt by full fine-tuning:\nsignal, then a floor of noise", fontsize=7, color=lm.ACCENT)
a2.set_xlim(0, 65)
a2.set_ylim(1e-4, 5)
a2.set_xlabel("index $i$ of singular value", fontsize=8)
a2.set_ylabel(r"singular value $\sigma_i$", fontsize=8)
a2.set_title("(b) the full update's spectrum", loc="left", fontsize=8.5)
print("learnt sv first 8", sv[:8].round(3), "median tail", np.median(sv[10:]))
lm.save(fig, __file__, "ch02_lowrank")
