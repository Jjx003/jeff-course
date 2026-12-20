"""Chapter 4: training a network with the engine we built.
 - ch04_moons: a 2-8-8-1 tanh network trained by plain full-batch gradient
   descent (eta = 0.3, 250 steps) on 80 points of a synthetic two-moons dataset, with
   the binary cross-entropy loss, using the chapter's scalar engine (Value)
   for every gradient. Snapshots of the decision regions and the loss curve.
   The same run repeated with the chapter's tensor engine (Tensor), starting
   from the same weights, is overlaid: the two loss curves agree to ~1e-15.
   Times per step are measured on this machine and printed."""
import sys, pathlib, math, random, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="283593")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_engine import Value, MLP, Tensor   # the chapter's code, verbatim

# ---------------- data and training ----------------
rng = np.random.default_rng(0)
def moons(n, noise=0.15):
    t = rng.uniform(0, np.pi, n // 2)
    A = np.c_[np.cos(t), np.sin(t)]; B = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.r_[A, B] + rng.normal(0, noise, (n, 2))
    Y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return (X - X.mean(0)) / X.std(0), Y

Xn, Yn = moons(80)
X, Y = Xn.tolist(), Yn.tolist()
random.seed(3)
model = MLP([2, 8, 8, 1])
params = model.parameters()
# same initial weights for the tensor run
Ws = [Tensor([[n.w[i].data for n in L.neurons] for i in range(len(L.neurons[0].w))]) for L in model.layers]
bs = [Tensor([[n.b.data for n in L.neurons]]) for L in model.layers]

T, eta = 250, 0.3
snaps = [0, 30, 90, 250]
saved, hist_s, hist_t = {}, [], []
t0 = time.time()
for step in range(T + 1):
    if step in snaps:
        saved[step] = ([np.array([[n.w[i].data for n in L.neurons] for i in range(len(L.neurons[0].w))])
                        for L in model.layers],
                       [np.array([[n.b.data for n in L.neurons]]) for L in model.layers])
    loss = 0
    for x, y in zip(X, Y):
        s = model(x)[0]                              # the logit
        loss = loss + (1 + s.exp()).log() - y * s    # cross-entropy
    loss = loss * (1 / len(X))
    for p in params:
        p.grad = 0.0
    loss.backward()
    for p in params:
        p.data -= eta * p.grad
    hist_s.append(loss.data)
t_scalar = (time.time() - t0) / (T + 1)

def tforward(Xa):
    H = Tensor(Xa)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        H = H @ W + b
        if i < len(Ws) - 1:
            H = H.tanh()
    return H

t0 = time.time()
for step in range(T + 1):
    S = tforward(Xn)
    L = ((1 + S.exp()).log() - Tensor(Yn[:, None]) * S).mean()
    for P in Ws + bs:
        P.grad = np.zeros_like(P.data)
    L.backward()
    for P in Ws + bs:
        P.data -= eta * P.grad
    hist_t.append(float(L.data))
t_tensor = (time.time() - t0) / (T + 1)
hist_s, hist_t = np.array(hist_s), np.array(hist_t)
print("max |loss difference| between engines:", np.max(np.abs(hist_s - hist_t)))
print(f"time per step: scalar {t_scalar*1e3:.1f} ms, tensor {t_tensor*1e3:.2f} ms, ratio {t_scalar/t_tensor:.0f}")

def predict(Xa, Wd, bd):
    H = Xa
    for i, (W, b) in enumerate(zip(Wd, bd)):
        H = H @ W + b
        if i < len(Wd) - 1:
            H = np.tanh(H)
    return H[:, 0]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.0))
cm = LinearSegmentedColormap.from_list("rb", ["#C9D3EE", "#FFFFFF", "#F6C3B5"])
g1 = np.linspace(-2.4, 2.4, 200); GX, GY = np.meshgrid(g1, g1)
G = np.c_[GX.ravel(), GY.ravel()]
w = 0.135
for k, s in enumerate(snaps):
    ax = fig.add_axes([0.005 + k * (w + 0.012), 0.12, w, 0.76])
    Wd, bd = saved[s]
    P = 1 / (1 + np.exp(-predict(G, Wd, bd).reshape(GX.shape)))
    ax.contourf(GX, GY, P, levels=np.linspace(0, 1, 21), cmap=cm)
    ax.contour(GX, GY, P, levels=[0.5], colors=lm.INK, linewidths=0.9)
    m = Yn == 0
    ax.scatter(Xn[m, 0], Xn[m, 1], s=6, facecolor="white", edgecolor=lm.ACCENT, lw=0.7, zorder=3)
    ax.scatter(Xn[~m, 0], Xn[~m, 1], s=6, color=lm.CORAL, lw=0, zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title(f"step {s}", fontsize=8.5)
    acc = np.mean((predict(Xn, Wd, bd) > 0) == (Yn == 1))
    ax.text(0.5, -0.03, f"{100*acc:.0f}% correct", transform=ax.transAxes, ha="center",
            va="top", fontsize=7.5, color=lm.GRAY)
ax = fig.add_axes([0.69, 0.2, 0.3, 0.68])
ax.semilogy(np.arange(T + 1), hist_t, color=lm.GOLD, lw=4.0, alpha=0.55, solid_capstyle="butt")
ax.semilogy(np.arange(T + 1), hist_s, color=lm.ACCENT, lw=1.2)
for s in snaps:
    ax.scatter([s], [hist_s[s]], s=14, color=lm.CORAL, zorder=4, edgecolor="white", lw=0.6)
ax.set_xlabel("gradient-descent step", fontsize=8)
ax.set_ylabel("loss", fontsize=8)
ax.tick_params(labelsize=7)
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([0.06, 0.1, 0.2, 0.4]))
ax.set_yticklabels(["0.06", "0.1", "0.2", "0.4"])
ax.text(0.97, 0.69, "(curves coincide)", color=lm.GRAY, fontsize=7, ha="right", va="top", transform=ax.transAxes)
ax.text(0.97, 0.93, "scalar engine", color=lm.ACCENT, fontsize=7.5, ha="right", va="top", transform=ax.transAxes)
ax.text(0.97, 0.79, "tensor engine", color=lm.GOLD, fontsize=7.5, ha="right", va="top", transform=ax.transAxes)
lm.save(fig, __file__, "ch04_moons")
