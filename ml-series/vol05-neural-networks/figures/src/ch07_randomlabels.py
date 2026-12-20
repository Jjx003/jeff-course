"""Chapter 7: a network will memorise labels that mean nothing.
Synthetic data: 500 training and 2000 test points in 20 dimensions, drawn from
a standard Gaussian; the true label (4 classes) is given by the signs of two
fixed random projections. An MLP 20-512-512-4 (ReLU, He initialisation) is
trained with minibatch SGD (batch 50, momentum 0.9, learning rate 0.004) on
the true labels, and separately on the same training labels randomly
shuffled. Training accuracy (solid) and test accuracy against the true
labels (dashed)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c

lm.setup(accent="283593")
D = 20
U = np.random.default_rng(0).standard_normal((D, 2))


def data(N, seed):
    r = np.random.default_rng(seed)
    X = r.standard_normal((N, D))
    P = X @ U
    return X, (P[:, 0] > 0) * 2 + (P[:, 1] > 0)


Xtr, ytr = data(500, 1)
Xte, yte = data(2000, 2)
y_shuffled = np.random.default_rng(5).permutation(ytr)
print("fraction of shuffled labels that happen to be right:", np.mean(y_shuffled == ytr))


def run(y, epochs=100, lr=0.004, width=512, seed=0):
    r = np.random.default_rng(seed)
    m = c.Seq(c.Linear(D, width, r), c.ReLU(), c.Linear(width, width, r), c.ReLU(),
              c.Linear(width, 4, r, 1.0))
    st, tr, te = {}, [c.accuracy(m, Xtr, y)], [c.accuracy(m, Xte, yte)]
    for _ in range(epochs):
        perm = r.permutation(len(y))
        for i in range(0, len(y), 50):
            idx = perm[i:i + 50]
            _, dZ, _ = c.xent(m.forward(Xtr[idx]), y[idx])
            m.backward(dZ)
            c.sgd_step(m, lr, mom=0.9, state=st)
        tr.append(c.accuracy(m, Xtr, y)); te.append(c.accuracy(m, Xte, yte))
    return np.array(tr), np.array(te)


fig, ax = lm.figure("text", aspect=0.55)
ep = np.arange(0, 101)
for y, col, name in ((ytr, lm.ACCENT, "true"), (y_shuffled, lm.CORAL, "shuffled")):
    tr, te = run(y)
    ax.plot(ep, 100 * tr, color=col, lw=1.8)
    ax.plot(ep, 100 * te, color=col, lw=1.4, ls=(0, (4, 2)))
    first = int(np.argmax(tr >= 1.0))
    print(name, "train 100% at epoch", first, "final test", te[-1], "train@10", tr[10])
ax.axhline(25, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(99, 21, "chance: 25%", color=lm.GRAY, fontsize=7, ha="right")
ax.set_xlim(0, 100); ax.set_ylim(15, 104)
ax.set_xlabel("epoch (passes through the 500 training points)")
ax.set_ylabel("accuracy (%)")
lm.annotate(ax, "training, true labels", xy=(9, 99.6), xytext=(22, 91), color=lm.ACCENT)
ax.text(58, 78, "test, true labels", color=lm.ACCENT, fontsize=8)
lm.annotate(ax, "training, shuffled labels", xy=(13, 82), xytext=(24, 64), color=lm.CORAL)
ax.text(58, 37, "test, shuffled labels", color=lm.CORAL, fontsize=8)
lm.save(fig, __file__, "ch07_randomlabels")
