"""Chapter 3: a gradient check catches bugs, and tells you where they are.
 - ch03_bugs: relative error, parameter by parameter, between centred finite
   differences (h = 1e-5, float64) and five backprop implementations for a
   4-5-5-3 tanh network with a mean squared-error loss on a batch of 8
   random examples. One implementation is correct; the other four each
   contain one classic bug. Dots are coloured by layer."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
rng = np.random.default_rng(7)
sizes = [4, 5, 5, 3]
N = 8
X = rng.normal(size=(N, sizes[0])); Y = rng.normal(size=(N, sizes[-1]))
Ws = [rng.normal(0, 1.0, (b, a)) for a, b in zip(sizes[:-1], sizes[1:])]
bs = [rng.normal(0, 0.3, b) for b in sizes[1:]]


def forward(Ws, bs):
    Hs, As = [X], []
    for l, (W, b) in enumerate(zip(Ws, bs)):
        A = Hs[-1] @ W.T + b; As.append(A)
        Hs.append(A if l == len(Ws) - 1 else np.tanh(A))
    return Hs, As


def loss(Ws, bs):
    return 0.5 * np.sum((forward(Ws, bs)[0][-1] - Y) ** 2) / N


def backprop(bug=None):
    Hs, As = forward(Ws, bs)
    D = (Hs[-1] - Y) / (1 if bug == "sum" else N)
    gW, gb = [None] * 3, [None] * 3
    for l in reversed(range(3)):
        gW[l] = D.T @ Hs[l]; gb[l] = D.sum(0)
        if l > 0:
            W = Ws[l].T if (bug == "transpose" and Ws[l].shape[0] == Ws[l].shape[1]) else Ws[l]
            if bug == "noderiv":
                D = D @ W
            elif bug == "preact":
                D = (D @ W) * (1 - As[l - 1] ** 2)       # tanh' evaluated at a, not h
            else:
                D = (D @ W) * (1 - Hs[l] ** 2)
    return gW, gb


def numeric(h=1e-5):
    gW = [np.zeros_like(W) for W in Ws]; gb = [np.zeros_like(b) for b in bs]
    for P, G in list(zip(Ws, gW)) + list(zip(bs, gb)):
        for i in np.ndindex(P.shape):
            o = P[i]
            P[i] = o + h; Lp = loss(Ws, bs)
            P[i] = o - h; Lm = loss(Ws, bs)
            P[i] = o
            G[i] = (Lp - Lm) / (2 * h)
    return gW, gb


nW, nb = numeric()
cases = [(None, "correct"), ("sum", "forgot the\n$1/N$ in BP1"), ("noderiv", "forgot $\\sigma'$\nin BP2"),
         ("transpose", "$\\mathbf{W}$ instead\nof $\\mathbf{W}^{\\mathsf{T}}$"), ("preact", "$\\tanh'$ from $a$\ninstead of $h$")]
layer_col = [lm.PURPLE, lm.BLUE, lm.CORAL]

fig, ax = lm.figure("wide", aspect=0.42)
ax.axhspan(1e-16, 1e-7, color=lm.GREEN, alpha=0.10, lw=0)
ax.axhspan(1e-7, 1e-4, color=lm.GOLD, alpha=0.12, lw=0)
ax.axhspan(1e-4, 10, color=lm.CORAL, alpha=0.08, lw=0)
for k, (bug, name) in enumerate(cases):
    gW, gb = backprop(bug)
    for l in range(3):
        a = np.r_[gW[l].ravel(), gb[l]]; n = np.r_[nW[l].ravel(), nb[l]]
        r = np.abs(a - n) / np.maximum(np.maximum(np.abs(a), np.abs(n)), 1e-12)
        r = np.maximum(r, 1.5e-12)
        jit = rng.uniform(-0.28, 0.28, r.size) * 0.6 + (l - 1) * 0.2
        ax.scatter(k + jit, r, s=9, color=layer_col[l], alpha=0.85, lw=0, zorder=3)
        print(name.replace("\n", " "), "layer", l + 1, "max rel", r.max(), "median", np.median(r))
ax.set_yscale("log")
ax.set_ylim(1e-12, 30)
ax.set_xlim(-0.6, len(cases) - 0.4)
ax.set_xticks(range(len(cases)), [c[1] for c in cases], fontsize=8)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("relative error per parameter")
tr = ax.get_yaxis_transform()
ax.text(1.01, 1e-9, "agree to\nabout ten\ndigits", transform=tr, fontsize=7.5, color=lm.GREEN, ha="left", va="center")
ax.text(1.01, 6e-6, "look\ncloser", transform=tr, fontsize=7.5, color=lm.WARN, ha="left", va="center")
ax.text(1.01, 1e-2, "a bug", transform=tr, fontsize=7.5, color=lm.CORAL, ha="left", va="center")
for l, c in enumerate(layer_col):
    ax.scatter([], [], s=14, color=c, label=f"layer {l+1}")
ax.legend(loc="upper left", ncol=3, fontsize=7.5, handletextpad=0.2, columnspacing=1.0, bbox_to_anchor=(0.0, 1.08))
lm.save(fig, __file__, "ch03_bugs")
