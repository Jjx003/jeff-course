"""Chapter 8: overfit a single batch, and what it does and does not catch.
Synthetic digits (font-rendered, not MNIST), MLP 784-256-128-10 with the
output layer initialised 10x smaller, AdamW lr 1e-3, no weight decay.
(a) 400 steps on ONE fixed batch of 32 examples, for correct code and three
    deliberate bugs. Dashed lines: the loss floors predicted in the text.
(b) the same four programs trained normally (minibatches of 128 from 8,000
    examples, 4 epochs): validation accuracy.
Also prints the opening puzzle of the chapter (20-epoch runs, lr 3e-3)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, AdamW, standardised_splits, log_softmax, train

lm.setup(accent="283593")
tr, va, te, _ = standardised_splits()
SIZES = [784, 256, 128, 10]


def double_softmax(Z):
    P = np.exp(log_softmax(Z))
    return P, lambda dP: P * (dP - (dP * P).sum(1, keepdims=True))


rng = np.random.default_rng(3)
bidx = rng.choice(len(tr[1]), 32, replace=False)
Xb, yb = tr[0][bidx], tr[1][bidx]
blank_value = tr[0].min()  # what an all-zero image becomes after standardising
cnt = np.bincount(yb, minlength=10) / 32
H = -(cnt[cnt > 0] * np.log(cnt[cnt > 0])).sum()
floor_ds = np.log(1 + 9 / np.e)
print("batch label counts", np.bincount(yb, minlength=10), "entropy floor %.4f" % H)
print("double-softmax floor %.4f" % floor_ds)

cases = {
    "correct": dict(color=lm.ACCENT),
    "double softmax": dict(color=lm.CORAL, fn=double_softmax),
    "blank inputs": dict(color=lm.GOLD, blank=True),
    "scrambled labels": dict(color=lm.PURPLE, scramble=True),
}
curves = {}
for name, c in cases.items():
    net = MLP(SIZES, seed=0, out_scale=0.1)
    opt = AdamW(net.params, lr=1e-3)
    X = np.full_like(Xb, blank_value) if c.get("blank") else Xb
    y = np.random.default_rng(7).permutation(yb) if c.get("scramble") else yb
    ls = []
    for k in range(400):
        loss, G = net.loss_grads(X, y, logit_fn=c.get("fn"))
        opt.step(net.params, G)
        ls.append(loss)
    curves[name] = np.array(ls)
    print(f"{name:18s} loss at 0, 100, 399: {ls[0]:.3f} {ls[100]:.4f} {ls[-1]:.5f}")

full = {}
for name, c in cases.items():
    Xtr, ytr = tr
    if c.get("blank"):
        Xtr = np.full_like(Xtr, blank_value)
    if c.get("scramble"):
        ytr = np.random.default_rng(7).permutation(ytr)
    log = train(MLP(SIZES, seed=0, out_scale=0.1), (Xtr, ytr), va, lr=1e-3, epochs=4,
                eval_every=25, logit_fn=c.get("fn"), warm=50)
    full[name] = log
    print(f"{name:18s} final val acc {log['va_acc'][-1]:.3f}")

# the chapter's opening puzzle: 20 epochs at the chapter's chosen settings
for name, fn in (("correct", None), ("double softmax", double_softmax)):
    net = MLP(SIZES, seed=0, out_scale=0.1)
    log = train(net, tr, va, lr=3e-3, epochs=20, warm=100, logit_fn=fn)
    Z = net.forward(va[0]); Zt = fn(Z)[0] if fn else Z
    rep = -log_softmax(Zt)[np.arange(len(va[1])), va[1]].mean()
    print(f"20 epochs, {name}: reported val loss {rep:.3f}, val acc {(Z.argmax(1) == va[1]).mean():.4f}, "
          f"last-50-step train loss {np.mean(log['loss'][-50:]):.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.3))
for name, c in cases.items():
    a1.plot(np.arange(1, 401), curves[name], color=c["color"], lw=1.6)
    a2.plot(full[name]["ev_step"], 100 * full[name]["va_acc"], color=c["color"], lw=1.6)
a1.set_yscale("log"); a1.set_ylim(2e-5, 40)
a1.set_xlim(0, 400)
a1.axhline(floor_ds, color=lm.CORAL, ls="--", lw=0.8)
a1.set_xlabel("step (always the same 32 examples)")
a1.set_ylabel("training loss (log scale)")
a1.set_title("(a) overfitting one batch", loc="left")
lm.annotate(a1, "double softmax: stalls at %.2f,\nabove the floor $\\ln(1+9/e)=%.2f$" % (curves["double softmax"][-1], floor_ds),
            xy=(300, curves["double softmax"][-1] * 0.93), xytext=(95, 0.07), color=lm.CORAL)
lm.annotate(a1, "blank inputs: stuck at the\nbatch's label entropy, %.2f" % H,
            xy=(70, H * 1.05), xytext=(95, 6.5), color="#a87a10")
a1.text(150, 5e-3, "correct", color=lm.ACCENT, fontsize=8, ha="left", va="center")
a1.text(150, 1.9e-3, "and scrambled labels:", color=lm.PURPLE, fontsize=8, ha="left", va="center")
a1.text(150, 7e-4, "both reach almost zero", color=lm.INK, fontsize=8, ha="left", va="center")

a2.set_ylim(0, 100); a2.set_xlim(0, full["correct"]["ev_step"][-1])
a2.axhline(10, color=lm.GRAY, ls=":", lw=0.8)
end = full["correct"]["ev_step"][-1]
last = {k: 100 * v["va_acc"][-1] for k, v in full.items()}
a2.text(end * 0.98, last["correct"] + 3, "correct", color=lm.ACCENT, fontsize=8, ha="right", va="bottom")
a2.text(end * 0.98, last["double softmax"] - 6, "double softmax", color=lm.CORAL, fontsize=8, ha="right", va="top")
a2.text(end * 0.98, 19, "blank inputs and scrambled\nlabels: chance (10%)", color="#5f646c", fontsize=7.5, ha="right", va="bottom")
a2.set_xlabel("step (minibatches of 128 from 8,000 examples)")
a2.set_ylabel("validation accuracy (%)")
a2.set_title("(b) the same programs, trained for real", loc="left")
lm.save(fig, __file__, "ch08_overfit")
