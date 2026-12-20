"""Chapter 7: one network, three ways of training it.
Synthetic two-moons data with heavy jitter: 80 training points, 2000 test
points. An MLP 2-128-128-2 (ReLU, He initialisation) trained with full-batch
gradient descent with momentum 0.9 (learning rate 0.1, 4000 steps):
(a) no regularisation, (b) weight decay lambda = 0.01 on the weight matrices,
(c) dropout after each hidden layer, keep probability 0.5. Shading: the
predicted probability of the coral class; line: the decision boundary."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c

lm.setup(accent="283593")
Xtr, ytr = c.moons(80, 0.3, seed=1)
Xte, yte = c.moons(2000, 0.3, seed=2)


def train(wd=0.0, p=1.0, steps=4000, lr=0.1, seed=0, width=128):
    rng = np.random.default_rng(seed)
    m = c.Seq(c.Linear(2, width, rng), c.ReLU(), c.Dropout(p, rng),
              c.Linear(width, width, rng), c.ReLU(), c.Dropout(p, rng),
              c.Linear(width, 2, rng, 1.0))
    st = {}
    for _ in range(steps):
        _, dZ, _ = c.xent(m.forward(Xtr), ytr)
        m.backward(dZ)
        c.sgd_step(m, lr, wd=wd, mom=0.9, state=st)
    return m


fig, axes = lm.figure("wide", aspect=0.34, ncols=3)
g = np.linspace(-2.6, 2.6, 260)
G1, G2 = np.meshgrid(g, g)
grid = np.c_[G1.ravel(), G2.ravel()]
for ax, (wd, p, title) in zip(axes, [(0.0, 1.0, "(a) no regularisation"),
                                     (0.01, 1.0, r"(b) weight decay, $\lambda=0.01$"),
                                     (0.0, 0.5, r"(c) dropout, $p=0.5$")]):
    m = train(wd, p)
    P = c.xent(m.forward(grid, train=False), np.zeros(len(grid), int))[2][:, 1].reshape(G1.shape)
    ax.contourf(G1, G2, P, levels=np.linspace(0, 1, 11), cmap=lm.cmap("diverging"), alpha=0.35)
    ax.contour(G1, G2, P, levels=[0.5], colors=lm.INK, linewidths=1.1)
    for k, col in ((0, lm.BLUE), (1, lm.CORAL)):
        ax.scatter(*Xtr[ytr == k].T, s=11, color=col, edgecolor="white", linewidth=0.5, zorder=5)
    tr, te = c.accuracy(m, Xtr, ytr), c.accuracy(m, Xte, yte)
    wnorm = np.sqrt(sum((l.params["W"] ** 2).sum() for l in m.layers() if "W" in l.params))
    print(title, "train", tr, "test", te, "weight norm", round(wnorm, 1))
    ax.text(0.03, 0.03, f"train {100 * tr:.0f}%   test {100 * te:.0f}%", transform=ax.transAxes,
            fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB")
fig.tight_layout(w_pad=0.6)
lm.save(fig, __file__, "ch07_regularisers")
