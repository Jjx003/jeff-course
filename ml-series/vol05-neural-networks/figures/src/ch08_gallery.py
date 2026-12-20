"""Chapter 8: a gallery of loss curves, every one from a real training run.
Synthetic digits (font-rendered, not MNIST). Unless stated: MLP 784-256-128-10,
output layer initialised 10x smaller, AdamW, minibatches of 128, 8,000
training examples. Each panel: raw minibatch loss (faint), its EMA (solid),
validation loss (dots)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, standardised_splits, train, ema

lm.setup(accent="283593")
plt = lm.plt
tr, va, te, _ = standardised_splits()
S = [784, 256, 128, 10]
E = 31  # evaluate every quarter epoch (62 steps per epoch)


def small_init(net, f):
    for W in net.W:
        W *= f
    return net


runs = []
# (a) healthy
runs.append(("(a) healthy", train(MLP(S, p_keep=0.8, out_scale=0.1), tr, va, lr=3e-3, wd=0.05,
                                  epochs=10, warm=60, eval_every=E)))
# (b) learning rate too low
runs.append(("(b) $\\eta$ too low", train(MLP(S, out_scale=0.1), tr, va, lr=1e-5, epochs=10,
                                                warm=0, schedule="const", eval_every=E)))
# (c) learning rate too high (Adam survives, but noisily and badly)
runs.append(("(c) $\\eta$ too high", train(MLP(S, out_scale=0.1), tr, va, lr=4e-2, epochs=10,
                                                 warm=0, schedule="const", eval_every=E)))
# (d) divergence (plain SGD, far too high)
runs.append(("(d) divergence", train(MLP(S, out_scale=0.1), tr, va, opt="sgd", lr=1.0, epochs=10,
                                     warm=0, schedule="const", eval_every=E)))
# (e) plateau: deep, narrow net initialised too small, plain SGD
runs.append(("(e) plateau, then drop", train(small_init(MLP([784] + [64] * 6 + [10]), 0.45), tr, va,
                                                opt="sgd", lr=0.1, epochs=10, warm=0, schedule="const",
                                                eval_every=E)))
# (f) overfitting: 1,000 examples, no regularisation
small = (tr[0][:1000], tr[1][:1000])
runs.append(("(f) overfitting", train(MLP(S, out_scale=0.1), small, va, lr=3e-3, epochs=80, warm=0,
                                      schedule="const", eval_every=4)))
# (g) underfitting: a linear model (no hidden layer)
runs.append(("(g) underfitting", train(MLP([784, 10], out_scale=0.1), tr, va, lr=3e-3, epochs=10,
                                       warm=0, schedule="const", eval_every=E)))
# (h) a bug: labels shuffled out of step with the images
bad = (tr[0], np.random.default_rng(7).permutation(tr[1]))
runs.append(("(h) validation stuck", train(MLP(S, out_scale=0.1), bad, va, lr=3e-3, epochs=10,
                                                 warm=0, schedule="const", eval_every=E)))

for name, log in runs:
    print(f"{name:28s} steps {len(log['step'])} diverged {log.get('diverged')} "
          f"final EMA {ema(log['loss'], 0.98)[-1]:.3f} val {log['va_loss'][-1] if len(log['va_loss']) else np.nan:.3f} "
          f"min val {np.min(log['va_loss']) if len(log['va_loss']) else np.nan:.3f}")

fig, axs = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.55), sharey=False,
                        gridspec_kw=dict(wspace=0.12, hspace=0.62))
for ax, (name, log) in zip(axs.flat, runs):
    st, ls = log["step"], log["loss"]
    ok = np.isfinite(ls)
    ax.plot(st[ok], np.minimum(ls[ok], 3.3), color=lm.ACCENT, lw=0.4, alpha=0.3)
    ax.plot(st[ok], np.minimum(ema(ls[ok], 0.95), 3.3), color=lm.ACCENT, lw=1.4)
    if len(log["ev_step"]):
        ax.plot(log["ev_step"], np.minimum(log["va_loss"], 3.3), "o", color=lm.CORAL, ms=1.8)
    ax.axhline(np.log(10), color=lm.GRAY, lw=0.6, ls=":")
    ax.set_ylim(0, 3.2)
    ax.set_xlim(0, st[-1] if "diverged" not in log else 40)
    ax.set_title(name, loc="left", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(lm.plt.MaxNLocator(3))
    if ax not in (axs[0, 0], axs[1, 0]):
        ax.set_yticklabels([])
    if "diverged" in log:
        k = log["diverged"]
        ax.cla()
        ax.plot(st[ok], ls[ok], "-o", color=lm.ACCENT, ms=2, lw=1.0)
        ax.set_yscale("log"); ax.set_ylim(1, 1e40); ax.set_xlim(0, 24)
        ax.yaxis.tick_right(); ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(False)
        ax.set_yticks([1e0, 1e10, 1e20, 1e30, 1e40])
        ax.tick_params(labelsize=6.5)
        ax.set_title(name, loc="left", fontsize=8.5)
        ax.plot([k], [3e37], "x", color=lm.CORAL, ms=6, mew=1.5)
        ax.text(k - 3, 1e27, "NaN at\nstep %d" % k, color=lm.CORAL, fontsize=7, va="center", ha="right")
        ax.text(13, 3e1, "log scale!", color="#5f646c", fontsize=6.8)
        print("divergence losses", np.array2string(ls, precision=2))
for ax in axs[1]:
    ax.set_xlabel("step", fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel("loss", fontsize=8)
a = axs[0, 0]
a.text(0.97, 0.5, "training\n(minibatch, EMA)", color=lm.ACCENT, fontsize=6.8, ha="right", transform=a.transAxes)
a.text(0.97, 0.26, "validation", color=lm.CORAL, fontsize=6.8, ha="right", transform=a.transAxes)
axs[0, 1].text(0.97, np.log(10) / 3.2 + 0.03, "$\\ln 10$", color="#5f646c", fontsize=7, ha="right",
               transform=axs[0, 1].transAxes)
lm.save(fig, __file__, "ch08_gallery")
