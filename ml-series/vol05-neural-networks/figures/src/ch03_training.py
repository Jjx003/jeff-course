"""Chapter 3: backprop in action.
 - ch03_training: a 2-24-24-1 network (tanh hidden, sigmoid output,
   cross-entropy loss) trained by plain full-batch gradient descent
   (eta = 0.05) on 200 points of a synthetic two-spirals dataset, with
   gradients from the same hand-written backprop as the chapter's listing.
   Snapshots of the decision regions, plus the loss and training accuracy."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="283593")
rng = np.random.default_rng(1)


def spirals(n=100, noise=0.25):
    t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
    s = 2 / (3 * np.pi)
    X0 = np.c_[t * np.cos(t), t * np.sin(t)] * s + rng.normal(0, noise * s, (n, 2))
    X1 = np.c_[-t * np.cos(t), -t * np.sin(t)] * s + rng.normal(0, noise * s, (n, 2))
    return np.r_[X0, X1], np.r_[np.zeros(n), np.ones(n)][:, None]


X, Y = spirals()
sizes = [2, 24, 24, 1]
params = [(rng.normal(0, 1 / np.sqrt(a), (b, a)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def forward(X, params):
    Hs = [X]
    for l, (W, b) in enumerate(params):
        A = Hs[-1] @ W.T + b
        Hs.append(1 / (1 + np.exp(-A)) if l == len(params) - 1 else np.tanh(A))
    return Hs


def fb(X, Y, params):
    Hs = forward(X, params)
    P = np.clip(Hs[-1], 1e-12, 1 - 1e-12); N = len(X)
    loss = -np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P))
    D = (Hs[-1] - Y) / N                     # BP1: sigmoid + cross-entropy
    g = [None] * len(params)
    for l in reversed(range(len(params))):
        W, b = params[l]
        g[l] = (D.T @ Hs[l], D.sum(0))       # BP4, BP3
        if l > 0:
            D = (D @ W) * (1 - Hs[l] ** 2)   # BP2 with tanh' = 1 - h^2
    return loss, g, Hs[-1]


snaps = [0, 300, 2000, 8000]
T = 8000; eta = 0.05
hist_L, hist_acc, saved = [], [], {}
for it in range(T + 1):
    if it in snaps:
        saved[it] = [(W.copy(), b.copy()) for W, b in params]
    loss, g, P = fb(X, Y, params)
    hist_L.append(loss); hist_acc.append(np.mean((P > 0.5) == Y))
    params = [(W - eta * gW, b - eta * gb) for (W, b), (gW, gb) in zip(params, g)]
print("final loss", hist_L[-1], "acc", hist_acc[-1], [hist_acc[s] for s in snaps])

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.85))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.55], height_ratios=[1, 0.0001], wspace=0.12,
                      left=0.01, right=0.99, top=0.9, bottom=0.17)
cm = LinearSegmentedColormap.from_list("rb", ["#C9D3EE", "#FFFFFF", "#F6C3B5"])
g1 = np.linspace(-2.3, 2.3, 220); GX, GY = np.meshgrid(g1, g1)
G = np.c_[GX.ravel(), GY.ravel()]
for k, s in enumerate(snaps):
    ax = fig.add_subplot(gs[0, k])
    Pg = forward(G, saved[s])[-1].reshape(GX.shape)
    ax.contourf(GX, GY, Pg, levels=np.linspace(0, 1, 21), cmap=cm)
    ax.contour(GX, GY, Pg, levels=[0.5], colors=lm.INK, linewidths=0.9)
    m = Y[:, 0] == 0
    ax.scatter(X[m, 0], X[m, 1], s=6, facecolor="white", edgecolor=lm.ACCENT, lw=0.7, zorder=3)
    ax.scatter(X[~m, 0], X[~m, 1], s=6, color=lm.CORAL, lw=0, zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"step {s}", fontsize=8.5)
    ax.text(0.5, -0.06, f"{100*hist_acc[s]:g}% correct", transform=ax.transAxes, ha="center",
            va="top", fontsize=7.5, color=lm.GRAY)
ax = fig.add_subplot(gs[0, 4])
pos = ax.get_position(); ax.set_position([pos.x0 + 0.095, pos.y0 + 0.02, pos.width - 0.095, pos.height - 0.02])
ax.semilogy(np.arange(T + 1), hist_L, color=lm.ACCENT, lw=1.5)
for s in snaps[1:]:
    ax.scatter([s], [hist_L[s]], s=14, color=lm.CORAL, zorder=4, edgecolor="white", lw=0.6)
ax.set_xlabel("gradient-descent step", fontsize=8)
ax.set_ylabel("cross-entropy loss", fontsize=8)
ax.set_xticks([0, 4000, 8000], ["0", "4000", "8000"])
ax.tick_params(labelsize=7)
from matplotlib.ticker import NullFormatter, FixedLocator
ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3]))
ax.set_yticklabels(["0.03", "0.1", "0.3"])
lm.save(fig, __file__, "ch03_training")
