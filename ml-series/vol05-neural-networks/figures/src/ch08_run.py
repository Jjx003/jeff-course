"""Chapter 8: a full training run, narrated (Section 8.7).
Synthetic digits (font-rendered with random distortions; NOT MNIST):
8,000 training, 2,000 validation, 4,000 test images of 28x28 pixels.
Steps, all printed: baselines; the loss at step zero; overfitting one batch;
run 1 (MLP 784-256-128-10, AdamW, peak lr 3e-3, 100-step warmup then cosine,
20 epochs, no regularisation); run 2 (same, plus augmentation, dropout and
weight decay, 40 epochs); the test set, once; error analysis.
Writes ch08_dashboard.pdf (four monitoring panels) and ch08_mistakes.pdf
(confusion matrix + misclassified test images)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap
from ch08_common import MLP, AdamW, standardised_splits, train, ema, log_softmax

lm.setup(accent="283593")
plt = lm.plt
t0 = time.time()
tr, va, te, (mu, sd) = standardised_splits()
S = [784, 256, 128, 10]

# ---- baselines
maj = np.bincount(tr[1]).argmax()
print(f"majority class {maj}: val acc {(va[1] == maj).mean():.4f}")
lin = train(MLP([784, 10], out_scale=0.1), tr, va, lr=3e-3, epochs=20, warm=100)
print(f"linear model (softmax regression): val loss {lin['va_loss'][-1]:.3f}, val acc {lin['va_acc'][-1]:.4f}")

# ---- loss at step zero
for sc in (1.0, 0.1):
    l0, _ = MLP(S, out_scale=sc).evaluate(*tr)
    print(f"initial loss, output scale {sc}: {l0:.3f}   (ln 10 = {np.log(10):.3f})")

# ---- overfit one batch
net = MLP(S, out_scale=0.1); opt = AdamW(net.params, lr=1e-3)
Xb, yb = tr[0][:32], tr[1][:32]
for k in range(300):
    loss, G = net.loss_grads(Xb, yb); opt.step(net.params, G)
print(f"one batch of 32 after 300 steps: loss {loss:.2e}")

# ---- run 1 and run 2
EV = 31
r1 = train(MLP(S, seed=0, out_scale=0.1), tr, va, lr=3e-3, epochs=20, warm=100, eval_every=EV,
           track_updates=True)
net2 = MLP(S, seed=0, out_scale=0.1, p_keep=0.9)
r2 = train(net2, tr, va, lr=3e-3, epochs=40, warm=100,
           wd=0.05, aug=True, eval_every=EV, track_updates=True)
for name, r in (("run 1", r1), ("run 2", r2)):
    i = int(np.argmin(r["va_loss"]))
    print(f"{name}: final train loss {r['tr_loss'][-1]:.4f} acc {r['tr_acc'][-1]:.4f} | "
          f"val loss {r['va_loss'][-1]:.3f} acc {r['va_acc'][-1]:.4f} | best val loss {r['va_loss'][i]:.3f} at step {r['ev_step'][i]} "
          f"| max val acc {r['va_acc'].max():.4f}")
    rat = np.array(r["ratio"])
    print(f"   median update/weight ratio per layer, steps 200-400: {np.round(np.median(rat[200:400], 0), 4)}; last 100: {np.round(np.median(rat[-100:], 0), 5)}")
    g = r["gnorm"]
    print(f"   grad norm: median first 100 {np.median(g[:100]):.2f}, middle {np.median(g[len(g)//2-50:len(g)//2+50]):.2f}, last 100 {np.median(g[-100:]):.2f}, max {g.max():.2f}")

# ---- the test set, once
tl, ta = net2.evaluate(*te)
print(f"run 2: TEST loss {tl:.3f}, TEST acc {ta:.4f}")
pred = net2.predict(te[0])
C = np.zeros((10, 10), int)
for t, p in zip(te[1], pred):
    C[t, p] += 1
off = C.copy(); np.fill_diagonal(off, 0)
pairs = sorted(((off[i, j], i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True)[:6]
print("most common confusions (count, true, predicted):", pairs)
print("per-class test accuracy:", np.round(np.diag(C) / C.sum(1), 3))
Z = net2.forward(te[0]); P = np.exp(log_softmax(Z))
wrong = np.nonzero(pred != te[1])[0]
conf = P[wrong, pred[wrong]]
print(f"{len(wrong)} test errors; median confidence on errors {np.median(conf):.2f}; "
      f"median confidence on correct {np.median(P[pred == te[1]].max(1)):.3f}")
print(f"total time {time.time() - t0:.0f}s")

# ================= figure: dashboard
fig, axs = plt.subplots(2, 2, figsize=(lm.WIDTHS["wide"], 4.3), gridspec_kw=dict(wspace=0.36, hspace=0.5))
a, b, c, d = axs.flat
for r, col, lab in ((r1, lm.CORAL, "run 1"), (r2, lm.ACCENT, "run 2")):
    a.plot(r["ev_step"], r["tr_loss"], color=col, lw=1.0, ls="--")
    a.plot(r["ev_step"], r["va_loss"], color=col, lw=1.6)
    b.plot(r["ev_step"], 100 * r["va_acc"], color=col, lw=1.6)
a.set_yscale("log"); a.set_ylim(3e-4, 3)
a.set_xlabel("step"); a.set_ylabel("loss (log scale)")
a.set_title("(a) training (dashed) and validation loss", loc="left")
i1 = int(np.argmin(r1["va_loss"]))
lm.annotate(a, "run 1: validation\nloss stops improving", xy=(r1["ev_step"][i1], r1["va_loss"][i1]),
            xytext=(1350, 0.5), color=lm.CORAL, va="center")
a.text(r1["ev_step"][-1] * 0.9, 1.3e-3, "run 1: memorised", color=lm.CORAL, fontsize=7.5, ha="right")
a.text(r2["ev_step"][-1] * 0.98, 0.045, "run 2", color=lm.ACCENT, fontsize=7.5, ha="right")
b.set_ylim(85, 100)
b.set_xlabel("step"); b.set_ylabel("validation accuracy (%)")
b.set_title("(b) validation accuracy", loc="left")
b.text(r1["ev_step"][-1] + 60, 100 * r1["va_acc"][-1] - 0.6, "run 1: no regularisation", color=lm.CORAL, fontsize=7.5, ha="left", va="top")
b.text(r2["ev_step"][-1], 88, "run 2: augmentation,\ndropout, weight decay", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")

c.plot(r2["step"], r2["gnorm"], color=lm.ACCENT, lw=0.4, alpha=0.3)
c.plot(r2["step"], ema(r2["gnorm"], 0.98), color=lm.ACCENT, lw=1.5)
c.set_xlabel("step"); c.set_ylabel("gradient norm $\\|\\mathbf{g}\\|$")
c.set_title("(c) run 2: gradient norm and learning rate", loc="left")
c.set_ylim(0, None)
c2 = c.twinx()
c2.plot(r2["step"], np.array(r2["lr"]) * 1e3, color=lm.GOLD, lw=1.3)
c2.tick_params(axis="y", colors="#a87a10")
c2.spines["right"].set_visible(True); c2.set_ylim(0, 3.3)
c.text(0.42, 0.86, "learning rate\n(right axis, $\\times10^{-3}$)", color="#a87a10", fontsize=7.5, transform=c.transAxes, va="top")

rat = np.array(r2["ratio"])
cols = [lm.ACCENT, lm.GREEN, lm.PURPLE]
names = ["layer 1 (784$\\to$256)", "layer 2 (256$\\to$128)", "layer 3 (128$\\to$10)"]
for j in range(3):
    d.plot(r2["step"], ema(rat[:, j], 0.98), color=cols[j], lw=1.4)
d.set_yscale("log"); d.set_ylim(1e-5, 3e-2)
d.axhspan(3e-4, 3e-3, color=lm.GRAY, alpha=0.12, lw=0)
d.text(r2["step"][-1] * 0.03, 4.2e-4, "rule of thumb: about $10^{-3}$", fontsize=7, color="#5f646c", va="center")
d.set_xlabel("step"); d.set_ylabel("update size / weight size")
d.set_title("(d) run 2: relative update per layer", loc="left")
for j in range(3):
    d.text(0.04, 0.27 - 0.085 * j, names[j], color=cols[j], fontsize=7, ha="left", va="top", transform=d.transAxes)
lm.save(fig, __file__, "ch08_dashboard")

# ================= figure: mistakes
ink = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", lm.ACCENT])
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.22)
ax = fig.add_subplot(gs[0])
R = C / C.sum(1, keepdims=True) * 100
offR = R.copy(); np.fill_diagonal(offR, 0.0)
im = ax.imshow(offR, cmap=LinearSegmentedColormap.from_list("w2c", ["#FFFFFF", lm.CORAL]), vmin=0, vmax=offR.max(), interpolation="nearest")
for i in range(10):
    for j in range(10):
        if i == j:
            ax.text(j, i, "%d" % round(R[i, i]), ha="center", va="center", fontsize=6, color=lm.ACCENT)
        elif C[i, j] >= 3:
            ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=6, color=lm.INK)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.tick_params(labelsize=7, length=0)
ax.set_xlabel("predicted digit"); ax.set_ylabel("true digit")
ax.set_title("(a) test-set confusions", loc="left")
for s in ax.spines.values():
    s.set_visible(False)
g = gs[1].subgridspec(3, 5, wspace=0.1, hspace=0.75)
order = wrong[np.argsort(-conf)][:15]
for k, idx in enumerate(order):
    axk = fig.add_subplot(g[k // 5, k % 5])
    axk.imshow((te[0][idx] * sd + mu).reshape(28, 28), cmap=ink, vmin=0, vmax=1)
    axk.set_xticks([]); axk.set_yticks([])
    for s in axk.spines.values():
        s.set_visible(True); s.set_color("#DDDDDD"); s.set_linewidth(0.4)
    axk.set_title(f"{te[1][idx]}$\\to${pred[idx]}\n{100 * P[idx, pred[idx]]:.0f}%", fontsize=6.8, pad=1.5, linespacing=1.0)
    if k == 0:
        axk.text(0, 1.75, "(b) its most confident mistakes",
                 transform=axk.transAxes, fontsize=9.5, ha="left", va="bottom")
lm.save(fig, __file__, "ch08_mistakes")
