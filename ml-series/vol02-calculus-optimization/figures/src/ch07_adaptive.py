"""Per-parameter learning rates on a long, narrow, axis-aligned valley with noisy gradients."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, ptitle, frame, star, start, TERRAIN, C_SGD, C_ADA, C_RMS, C_ADAM, C_MB

LAM = np.array([0.05, 10.0])       # shallow along w1, steep along w2
SIG = 0.2                          # gradient-noise standard deviation per coordinate
T0 = np.array([-4.5, 1.0])
K = 100
def f(t): return 0.5*np.sum(LAM*t**2, axis=-1)

def run(method, seed=0, **hp):
    rng = np.random.default_rng(seed)
    t = T0.copy(); m = np.zeros(2); v = np.zeros(2); out = [t.copy()]; lr = []
    for k in range(1, K + 1):
        g = LAM*t + SIG*rng.standard_normal(2)
        if method == "sgd":
            step = hp["eta"]*g; lr.append(np.full(2, hp["eta"]))
        elif method == "mom":
            m = hp["beta"]*m + g; step = hp["eta"]*m; lr.append(np.full(2, hp["eta"]))
        elif method == "adagrad":
            v = v + g**2; e = hp["eta"]/(np.sqrt(v) + 1e-8); step = e*g; lr.append(e)
        elif method == "rmsprop":
            v = hp["beta"]*v + (1 - hp["beta"])*g**2; e = hp["eta"]/(np.sqrt(v) + 1e-8); step = e*g; lr.append(e)
        elif method == "adam":
            b1, b2 = 0.9, 0.999
            m = b1*m + (1 - b1)*g; v = b2*v + (1 - b2)*g**2
            mh = m/(1 - b1**k); vh = v/(1 - b2**k)
            e = hp["eta"]/(np.sqrt(vh) + 1e-8); step = e*mh; lr.append(e)
        t = t - step; out.append(t.copy())
    return np.array(out), np.array(lr)

methods = [("SGD", "sgd", dict(eta=0.15), C_SGD),
           ("SGD + momentum", "mom", dict(eta=0.05, beta=0.9), C_MB),
           ("AdaGrad", "adagrad", dict(eta=0.5), C_ADA),
           ("RMSProp", "rmsprop", dict(eta=0.1, beta=0.9), C_RMS),
           ("Adam", "adam", dict(eta=0.1), C_ADAM)]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
xs = np.linspace(-5, 1, 300); ys = np.linspace(-1.3, 1.3, 140)
Xg, Yg = np.meshgrid(xs, ys); Z = f(np.stack([Xg, Yg], -1))
W, Hh = 0.315, 0.3
cells = [(0.0, 0.55), (0.34, 0.55), (0.68, 0.55), (0.0, 0.1), (0.34, 0.1)]
for (name, key, hp, c), (px, py) in zip(methods, cells):
    ax = fig.add_axes([px + 0.01, py, W, Hh])
    ax.contourf(Xg, Yg, Z, levels=np.linspace(0, 9, 60), cmap=TERRAIN, alpha=0.7, zorder=0)
    ax.contour(Xg, Yg, Z, levels=[0.02, 0.06, 0.15, 0.3, 0.6, 1.2, 2.4, 4.5, 7], colors=lm.ACCENT,
               linewidths=0.35, alpha=0.45)
    P, lr = run(key, **hp)
    ax.plot(P[:, 0], P[:, 1], "-", color=c, lw=0.8, zorder=5)
    ax.plot(P[:, 0], P[:, 1], "o", color=c, ms=1.3, mew=0, zorder=5)
    for kk in (25, 50, 100):
        ax.plot(*P[kk], "o", ms=3.6, color="white", mec=c, mew=1.0, zorder=7)
        ax.text(P[kk, 0], P[kk, 1] - 0.3, f"{kk}", color=c, fontsize=7, ha="center", va="top", zorder=8)
    start(ax, T0); star(ax, (0, 0), s=40)
    ax.set_xlim(-5, 1); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); frame(ax)
    fig.text(px + 0.01, py + Hh + 0.015, name, color=c, fontsize=8.5, va="bottom")

ax = fig.add_axes([0.745, 0.1, 0.245, 0.3])
for name, key, hp, c in methods:
    L = np.mean([f(run(key, seed=s_, **hp)[0]) for s_ in range(40)], 0)
    ax.semilogy(np.arange(K + 1), L, color=c, lw=1.1)
    print(name, "loss@100", L[100])
ax.set_xlim(0, K); ax.set_ylim(5e-3, 10)
ax.set_yticks([1e-2, 1e-1, 1, 10])
ax.set_xlabel("step $k$", labelpad=0, fontsize=8); ax.tick_params(labelsize=7)
fig.text(0.70, 0.415, "loss (mean of 40 runs)", fontsize=8.5, va="bottom")
lm.save(fig, __file__, "ch07_adaptive")
