"""Chapter 3: what gradients cost.
 - ch03_cost: (a) measured wall-clock time to compute the full gradient of a
   two-hidden-layer ReLU MLP (batch of 32, NumPy, one CPU) by centred finite
   differences versus by backpropagation, as the parameter count grows; a
   plain forward pass is shown for reference. Finite differences are timed
   on a random sample of parameters and scaled up (each parameter costs the
   same two forward passes), which keeps the script under a minute.
   (b) exact multiply-add counts per layer, forward versus backward, for a
   784-512-512-512-10 network."""
import os, sys, pathlib, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
rng = np.random.default_rng(0)
N, D, K = 32, 20, 5


def make(n):
    sizes = [D, n, n, K]
    return [(rng.normal(0, 1 / np.sqrt(a), (b, a)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def forward(X, Y, params):
    H = X
    for W, b in params[:-1]:
        H = np.maximum(H @ W.T + b, 0)
    W, b = params[-1]
    return 0.5 * np.sum((H @ W.T + b - Y) ** 2) / X.shape[0]


def fwd_bwd(X, Y, params):
    Hs, As = [X], []
    for l, (W, b) in enumerate(params):
        A = Hs[-1] @ W.T + b; As.append(A)
        Hs.append(A if l == len(params) - 1 else np.maximum(A, 0))
    D_ = (Hs[-1] - Y) / X.shape[0]
    g = [None] * len(params)
    for l in reversed(range(len(params))):
        W, b = params[l]
        g[l] = (D_.T @ Hs[l], D_.sum(0))
        if l > 0:
            D_ = (D_ @ W) * (As[l - 1] > 0)
    return g


def best(fn, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return min(t)


widths = [4, 8, 16, 32, 64, 128, 256, 512]
P, tf, tb, tfd = [], [], [], []
X = rng.normal(size=(N, D)); Y = rng.normal(size=(N, K))
for n in widths:
    params = make(n)
    p = sum(W.size + b.size for W, b in params)
    P.append(p)
    tf.append(best(lambda: forward(X, Y, params), 200))
    tb.append(best(lambda: fwd_bwd(X, Y, params), 200))
    # finite differences: time a sample of parameters, scale to all p
    flat = [(W, i) for W, b in params for i in np.ndindex(W.shape)][:: max(1, p // 300)][:300]
    def fd():
        for W, i in flat:
            o = W[i]; W[i] = o + 1e-5; forward(X, Y, params); W[i] = o - 1e-5; forward(X, Y, params); W[i] = o
    tfd.append(best(fd, 3) / len(flat) * p)
P, tf, tb, tfd = map(np.array, (P, tf, tb, tfd))
print("P", P); print("bwd/fwd", tb / tf); print("fd/bp", tfd / tb)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.38))
ax.loglog(P, tfd, "-o", color=lm.CORAL, ms=3.5)
ax.loglog(P, tb, "-o", color=lm.ACCENT, ms=3.5)
ax.loglog(P, tf, "--", color=lm.GRAY, lw=1.2)
ax.text(P[-3], tfd[-3] * 2.2, "finite differences", color=lm.CORAL, ha="right", fontsize=8.5)
ax.text(P[-1], tb[-1] * 2.6, "backprop", color=lm.ACCENT, ha="right", fontsize=8.5)
ax.text(P[-1] * 1.25, tf[-1] / 1.5, "one\nforward\npass", color=lm.GRAY, ha="left", fontsize=7.5, va="top")
i = len(P) - 1
ax.annotate("", xy=(P[i] * 1.25, tfd[i]), xytext=(P[i] * 1.25, tb[i]),
            arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7))
r = tfd[i] / tb[i]; e = int(np.floor(np.log10(r)))
ax.text(P[i] * 1.45, np.sqrt(tfd[i] * tb[i]), f"about\n$\\times {r/10**e:.0f}\\cdot 10^{{{e}}}$",
        fontsize=8, va="center")
ax.set_xlim(P[0] / 1.5, P[-1] * 6)
ax.set_xlabel(r"number of parameters $P$")
ax.set_ylabel("seconds per full gradient")
ax.set_title("(a) measured time", loc="left", fontsize=9)

sizes = [784, 512, 512, 512, 10]
Nb = 1
fw = [a * b for a, b in zip(sizes[:-1], sizes[1:])]
bw_w = fw[:]                       # weight gradient: same size matmul
bw_d = [0] + fw[1:]                # delta propagation: not needed into the input
lay = np.arange(len(fw)); w = 0.36
bx.bar(lay - w / 2, np.array(fw) / 1e3, w, color=lm.GRAY, alpha=0.75, label="forward")
bx.bar(lay + w / 2, np.array(bw_w) / 1e3, w, color=lm.ACCENT, label="backward: weight gradient")
bx.bar(lay + w / 2, np.array(bw_d) / 1e3, w, bottom=np.array(bw_w) / 1e3, color=lm.BLUE, alpha=0.65,
       label=r"backward: pass $\delta$ down")
bx.set_xticks(lay, [f"layer {l+1}\n{a}$\\to${b}" for l, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))],
              fontsize=7.5)
bx.set_ylabel("multiply-adds per example (thousands)")
bx.set_title("(b) counted work", loc="left", fontsize=9)
bx.legend(loc="upper right", fontsize=7.5, handlelength=1.2)
bx.set_ylim(0, 960)
tot_f, tot_b = sum(fw), sum(bw_w) + sum(bw_d)
bx.text(-0.4, 560, f"total backward / forward\n$= {tot_b/tot_f:.2f}$", fontsize=8, ha="left")
print("ratio", tot_b / tot_f, tot_f)
lm.save(fig, __file__, "ch03_cost")
