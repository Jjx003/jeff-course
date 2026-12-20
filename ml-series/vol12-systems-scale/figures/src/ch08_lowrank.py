"""Chapter 8, Section 5: the fine-tuning update is low-rank (synthetic digits).

Pretrain a 196-300-100-5 MLP on the digits 0-4 (about 4,000 synthetic
images; see ch08_common).  Then adapt it to a new task, the digits 5-9,
from only 500 labelled images, with a fresh 5-way output layer.
  (a) Full fine-tuning (all weights, Adam lr 3e-4): fraction of the squared
      Frobenius norm captured by the top-r singular values, for the
      pretrained hidden-layer weights W and for the update dW = W_ft - W.
  (b) Test accuracy on the new task against the number of trainable
      parameters: output layer only; LoRA (W + A B on both hidden layers,
      A random, B zero-initialised, plus the output layer) at ranks
      1..32; full fine-tuning.  Mean of three seeds, bars = min/max.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import ch08_common as c
import lmstyle as lm

lm.setup(accent="424949")
X, y = c.make_digits(8000, seed=1)
Xt, yt = c.make_digits(2000, seed=2)
old = y < 5
pre = c.MLP([196, 300, 100, 5], seed=0).fit(X[old], c.one_hot(y[old], 5), epochs=15,
                                              batch=128, lr=1e-3)
print("pretrained accuracy on 0-4:", pre.accuracy(Xt[yt < 5], yt[yt < 5]))
Wp, bp = pre.get()
NFT = 500
Xf, yf = X[~old][:NFT], y[~old][:NFT] - 5
Yf = c.one_hot(yf, 5)
Xn, yn = Xt[yt >= 5], yt[yt >= 5] - 5
EP = 60


def from_pretrained(seed):
    n = c.MLP([196, 300, 100, 5], seed=seed + 11)
    n.W[:2] = [w.copy() for w in Wp[:2]]
    n.b[:2] = [b.copy() for b in bp[:2]]
    return n


def lora_fit(r, seed, lr=1e-3, batch=64):
    """Train A_i (in x r), B_i (r x out) on the two hidden layers + the head."""
    rng = np.random.default_rng(seed)
    net = from_pretrained(seed)
    As = [rng.normal(0, 1 / np.sqrt(Wp[i].shape[0]), (Wp[i].shape[0], r)) for i in range(2)]
    Bs = [np.zeros((r, Wp[i].shape[1])) for i in range(2)]
    params = As + Bs + [net.W[2], net.b[2]]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(EP):
        idx = rng.permutation(NFT)
        for s in range(0, NFT, batch):
            j = idx[s:s + batch]
            for i in range(2):
                net.W[i] = Wp[i] + As[i] @ Bs[i]
            _, gW, gb = net.grads(Xf[j], Yf[j])
            gs = [gW[i] @ Bs[i].T for i in range(2)] + [As[i].T @ gW[i] for i in range(2)] \
                + [gW[2], gb[2]]
            t += 1
            for k, (p, g) in enumerate(zip(params, gs)):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                p -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    for i in range(2):
        net.W[i] = Wp[i] + As[i] @ Bs[i]
    return net.accuracy(Xn, yn)


def head_only(seed):
    H = lambda Z: np.maximum(np.maximum(Z @ Wp[0] + bp[0], 0) @ Wp[1] + bp[1], 0)
    h = c.MLP([100, 5], seed=seed + 11).fit(H(Xf), Yf, epochs=EP, batch=64, lr=1e-3, seed=seed)
    return h.accuracy(H(Xn), yn)


seeds = (0, 1, 2)
ranks = [1, 2, 4, 8, 16, 32]
full_acc, energy = [], None
for sd in seeds:
    ft = from_pretrained(sd).fit(Xf, Yf, epochs=EP, batch=64, lr=3e-4, seed=sd)
    full_acc.append(ft.accuracy(Xn, yn))
    if sd == 0:
        energy = []
        for i in range(2):
            sW = np.linalg.svd(Wp[i], compute_uv=False)
            sD = np.linalg.svd(ft.W[i] - Wp[i], compute_uv=False)
            energy.append((np.cumsum(sW ** 2) / np.sum(sW ** 2),
                           np.cumsum(sD ** 2) / np.sum(sD ** 2)))
            print(f"layer {i + 1}: top-4 energy W {energy[-1][0][3]:.3f}, dW {energy[-1][1][3]:.3f};"
                  f" top-16 W {energy[-1][0][15]:.3f}, dW {energy[-1][1][15]:.3f};"
                  f" |dW|/|W| = {np.linalg.norm(ft.W[i] - Wp[i]) / np.linalg.norm(Wp[i]):.3f}")
head = [head_only(sd) for sd in seeds]
lora = np.array([[lora_fit(r, sd) for sd in seeds] for r in ranks])
n_head = 100 * 5 + 5
n_lora = [r * (196 + 300) + r * (300 + 100) + n_head for r in ranks]
n_full = 196 * 300 + 300 + 300 * 100 + 100 + n_head
print("head only", np.mean(head), head)
for r, n, a in zip(ranks, n_lora, lora):
    print(f"LoRA r={r}: {n} params, acc {a.mean():.3f} {a}")
print("full", n_full, np.mean(full_acc), full_acc)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                             gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.3))
rr = np.arange(1, 101)
for i, ls in enumerate(["-", "--"]):
    eW, eD = energy[i]
    a1.plot(rr, eD[:100], color=lm.CORAL, lw=1.6, ls=ls)
    a1.plot(rr, eW[:100], color=lm.ACCENT, lw=1.4, ls=ls)
a1.text(1.15, 0.80, r"updates $\Delta\mathbf{W}$", color=lm.CORAL, fontsize=8)
a1.text(20, 0.17, r"pretrained $\mathbf{W}$", color=lm.ACCENT, fontsize=8)
from matplotlib.lines import Line2D
a1.legend(handles=[Line2D([], [], color="#666666", lw=1.3, ls="-", label=r"layer 1 (196$\times$300)"),
                   Line2D([], [], color="#666666", lw=1.3, ls="--", label=r"layer 2 (300$\times$100)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=6.8, handlelength=2,
          columnspacing=0.8)
a1.set_xscale("log")
a1.set_xticks([1, 4, 16, 64]); a1.set_xticklabels(["1", "4", "16", "64"])
a1.set_ylim(0, 1.22)
a1.set_yticks([0, 0.25, 0.5, 0.75, 1])
a1.set_xlabel("rank $r$")
a1.set_ylabel("share of squared norm\nin top $r$ directions")
a1.set_title("(a) the update is nearly low-rank", fontsize=9)

a2.errorbar([n_head], [np.mean(head)], yerr=[[np.mean(head) - min(head)], [max(head) - np.mean(head)]],
            fmt="s", color=lm.GRAY, ms=4.5, capsize=2, lw=1)
mean = lora.mean(1)
a2.errorbar(n_lora, mean, yerr=[mean - lora.min(1), lora.max(1) - mean], fmt="o-",
            color=lm.ACCENT, ms=3.5, capsize=2, lw=1.4)
for r, n, mu in zip(ranks, n_lora, mean):
    if r in (1, 4, 32):
        a2.text(n, mu - 0.03, f"$r={r}$", ha="center", va="top", fontsize=7, color=lm.ACCENT)
fm = np.mean(full_acc)
a2.errorbar([n_full], [fm], yerr=[[fm - min(full_acc)], [max(full_acc) - fm]], fmt="D",
            color=lm.CORAL, ms=4.5, capsize=2, lw=1)
a2.axhline(fm, color=lm.CORAL, lw=0.7, ls=":")
a2.text(n_head, np.mean(head) - 0.03, "output layer\nonly", ha="center", va="top", fontsize=7,
        color="#555555")
a2.text(n_full, fm - 0.03, "full\nfine-tuning", ha="center", va="top", fontsize=7, color=lm.CORAL)
a2.text(5200, 0.872, "LoRA", color=lm.ACCENT, fontsize=8, ha="center")
a2.set_xscale("log")
a2.set_xlim(250, 2.2e5)
a2.set_ylim(0.66, 0.95)
a2.set_xlabel("trainable parameters")
a2.set_ylabel("accuracy on new task")
a2.set_title("(b) a few directions recover most of it", fontsize=9)
lm.save(fig, __file__, "ch08_lowrank")
