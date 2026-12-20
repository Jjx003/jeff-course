"""Chapter 4: what forgetting to zero the gradients does.
 - ch04_zerograd: the two-moons network of ch04_moons (same data, same initial
   weights, eta = 0.3, 250 full-batch steps), trained twice with the chapter's
   tensor engine (ch04_engine.Tensor, which reproduces the scalar engine's run
   to ~1e-15): once correctly, resetting every .grad to zero before
   loss.backward(), and once with the reset left out, so that .grad becomes
   the running sum of every gradient so far. (a) the loss; (b) the length of
   the vector actually used for each update (all .grad entries stacked). The
   correct run's .grad is checked against the true gradient at its weights."""
import sys, pathlib, random
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from ch04_engine import Tensor, MLP          # the chapter's code, verbatim

lm.setup(accent="283593")

# the same data and initial weights as ch04_moons.py
rng = np.random.default_rng(0)
def moons(n, noise=0.15):
    t = rng.uniform(0, np.pi, n // 2)
    A = np.c_[np.cos(t), np.sin(t)]; B = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.r_[A, B] + rng.normal(0, noise, (n, 2))
    Y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return (X - X.mean(0)) / X.std(0), Y

Xn, Yn = moons(80)
random.seed(3)
model = MLP([2, 8, 8, 1])
W0 = [np.array([[n.w[i].data for n in L.neurons] for i in range(len(L.neurons[0].w))])
      for L in model.layers]
b0 = [np.array([[n.b.data for n in L.neurons]]) for L in model.layers]
T, eta = 250, 0.3


def loss_of(Ws, bs):
    H = Tensor(Xn)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        H = H @ W + b
        if i < len(Ws) - 1:
            H = H.tanh()
    return ((1 + H.exp()).log() - Tensor(Yn[:, None]) * H).mean()


def run(reset):
    Ws = [Tensor(w.copy()) for w in W0]; bs = [Tensor(b.copy()) for b in b0]
    losses, used, true = [], [], []
    for step in range(T + 1):
        # the true gradient at the current weights, on fresh copies
        Wc = [Tensor(W.data.copy()) for W in Ws]; bc = [Tensor(b.data.copy()) for b in bs]
        loss_of(Wc, bc).backward()
        true.append(np.sqrt(sum((P.grad ** 2).sum() for P in Wc + bc)))
        # the training step itself
        L = loss_of(Ws, bs)
        if reset:
            for P in Ws + bs:
                P.grad = np.zeros_like(P.data)        # forget the previous step
        L.backward()
        used.append(np.sqrt(sum((P.grad ** 2).sum() for P in Ws + bs)))
        for P in Ws + bs:
            P.data -= eta * P.grad
        losses.append(float(L.data))
    return np.array(losses), np.array(used), np.array(true)

ok_L, ok_u, ok_t = run(True)
bad_L, bad_u, _ = run(False)
assert np.allclose(ok_u, ok_t)
print("correct loss at 0/100/250:", ok_L[[0, 100, 250]])
print("no reset loss at 0/50/100/150/200/250:", bad_L[[0, 50, 100, 150, 200, 250]])
print("no reset: min loss", bad_L.min(), "at", bad_L.argmin(), "; max after that", bad_L[bad_L.argmin():].max())

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.25))
ax1 = fig.add_axes([0.10, 0.19, 0.37, 0.69]); ax2 = fig.add_axes([0.61, 0.19, 0.37, 0.69])
steps = np.arange(T + 1)
ax1.semilogy(steps, bad_L, color=lm.CORAL, lw=0.9)
ax1.semilogy(steps, ok_L, color=lm.ACCENT, lw=1.7)
ax1.text(245, ok_L[200] * 0.3, "reset each step", color=lm.ACCENT, fontsize=7.5, ha="right", va="top")
i0 = int(bad_L.argmin())
ax1.text(i0 + 8, bad_L[i0] * 2, "reset\nforgotten", color=lm.CORAL, fontsize=7.5, ha="left", va="center")
ax1.set_xlabel("gradient-descent step")
ax1.set_ylabel("loss")
ax1.set_xticks([0, 100, 200]); ax1.set_xlim(0, 255)
ax1.set_title("(a) the loss", fontsize=8.5, loc="left")

ax2.semilogy(steps, bad_u, color=lm.CORAL, lw=1.3)
ax2.semilogy(steps, ok_u, color=lm.ACCENT, lw=1.7)
ax2.text(245, bad_u[-1] * 0.45, "reset forgotten:\na running sum", color=lm.CORAL, fontsize=7.5,
         ha="right", va="top")
ax2.text(245, ok_u[-1] * 0.5, "reset each step:\nthe true gradient", color=lm.ACCENT, fontsize=7.5,
         ha="right", va="top")
ax2.set_xlabel("gradient-descent step")
ax2.set_ylabel("length of the step's .grad")
ax2.set_xticks([0, 100, 200]); ax2.set_xlim(0, 255)
ax2.set_ylim(ok_u.min() * 0.1, bad_u.max() * 3)
ax2.set_title("(b) what each step used", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_zerograd")
