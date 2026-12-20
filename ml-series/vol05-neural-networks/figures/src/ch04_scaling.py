"""Chapter 4: why scalars don't scale.
 - ch04_scaling: for 2-w-w-1 tanh MLPs (w = 2 ... 64) on a batch of 32
   examples, (a) the number of nodes in the computational graph built by the
   chapter's scalar engine (Value) and by its tensor engine (Tensor), and
   (b) measured wall-clock time for one gradient (forward + backward, the best
   of 3 repeats, Python's garbage collector paused while timing), against the number of parameters. Both engines are the
   chapter's code verbatim (ch04_engine.py), on one CPU core."""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import sys, pathlib, random, time, gc
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from ch04_engine import Value, MLP, Tensor

lm.setup(accent="283593")
random.seed(0); rng = np.random.default_rng(0)
B = 32
X = rng.normal(size=(B, 2)); Y = (rng.uniform(size=B) > 0.5) * 1.0


def count(root):
    seen, stack = set(), [root]
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v); stack.extend(v._parents)
    return len(seen)


widths = [2, 4, 8, 16, 32, 64]
P, n_s, n_t, t_s, t_t = [], [], [], [], []
for w in widths:
    model = MLP([2, w, w, 1]); params = model.parameters(); P.append(len(params))
    def scalar_step():
        loss = 0
        for x, y in zip(X.tolist(), Y.tolist()):
            s = model(x)[0]
            loss = loss + (1 + s.exp()).log() - y * s
        loss = loss * (1 / B)
        loss.backward()
        return loss
    Ws = [Tensor(rng.normal(size=(a, b))) for a, b in [(2, w), (w, w), (w, 1)]]
    bs = [Tensor(np.zeros((1, b))) for b in [w, w, 1]]
    def tensor_step():
        H = Tensor(X)
        for i in range(3):
            H = H @ Ws[i] + bs[i]
            if i < 2:
                H = H.tanh()
        L = ((1 + H.exp()).log() - Tensor(Y[:, None]) * H).mean()
        L.backward()
        return L
    ts, tt = [], []
    for _ in range(3):
        gc.collect(); gc.disable()
        t0 = time.perf_counter(); Ls = scalar_step(); ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); Lt = tensor_step(); tt.append(time.perf_counter() - t0)
        gc.enable()
    n_s.append(count(Ls)); n_t.append(count(Lt)); t_s.append(min(ts)); t_t.append(min(tt))
    print(w, P[-1], n_s[-1], n_t[-1], f"{t_s[-1]*1e3:.1f} ms", f"{t_t[-1]*1e3:.3f} ms")
P = np.array(P)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.3))
ax1 = fig.add_axes([0.11, 0.18, 0.36, 0.7]); ax2 = fig.add_axes([0.62, 0.18, 0.36, 0.7])
for ax, ys, yt in [(ax1, n_s, n_t), (ax2, np.array(t_s) * 1e3, np.array(t_t) * 1e3)]:
    ax.loglog(P, ys, "o-", color=lm.CORAL, ms=3.2, lw=1.5)
    ax.loglog(P, yt, "o-", color=lm.ACCENT, ms=3.2, lw=1.5)
    ax.set_xlabel("parameters")
    ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10", "100", "1000"])
ax1.set_ylabel("nodes in the graph")
ax2.set_ylabel("time per gradient (ms)")
ax1.set_title("(a) graph size", fontsize=8.5, loc="left")
ax2.set_title("(b) time", fontsize=8.5, loc="left")
ax1.text(P[3], n_s[3] * 3, "scalar engine", color=lm.CORAL, fontsize=7.5, ha="right")
ax1.text(P[3], n_t[3] * 5.5, "tensor engine", color=lm.ACCENT, fontsize=7.5, ha="center")
ax2.text(P[3], t_s[3] * 1e3 * 3, "scalar engine", color=lm.CORAL, fontsize=7.5, ha="right")
ax2.text(P[3], t_t[3] * 1e3 * 2.5, "tensor engine", color=lm.ACCENT, fontsize=7.5, ha="center")
ax1.text(P[3], n_t[3] * 2.0, f"({n_t[-1]} nodes at every width)", color=lm.ACCENT, fontsize=7, ha="center")
r = t_s[-1] / t_t[-1]
ax2.annotate("", xy=(P[-1] * 1.25, t_t[-1] * 1e3), xytext=(P[-1] * 1.25, t_s[-1] * 1e3),
             arrowprops=dict(arrowstyle="<->", color=lm.GRAY, lw=0.7, shrinkA=1, shrinkB=1))
ax2.text(P[-1] * 1.45, np.sqrt(t_s[-1] * t_t[-1]) * 1e3, f"{r:.0f}" + r"$\times$", color=lm.INK, fontsize=7.5,
         ha="left", va="center")
ax2.set_xlim(right=P[-1] * 4)
ax1.set_ylim(bottom=8)
lm.save(fig, __file__, "ch04_scaling")
