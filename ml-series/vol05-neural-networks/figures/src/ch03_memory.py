"""Chapter 3: the memory cost of backprop.
 - ch03_memory: memory in use (float32, MB) at each stage of one training step
   for an MLP 784-1024x6-10 on a batch of 2048: parameters (constant),
   activations stored for the backward pass (grow during the forward pass,
   released layer by layer during the backward pass), and parameter gradients
   (accumulate during the backward pass). Inference (forward only, nothing
   stored) shown for comparison. Simple bookkeeping model: for layer l we keep
   its input h^(l-1) (needed for the weight gradient) and a 1-byte mask of
   which units were active (needed for ReLU'); for inference only the current
   input and output of a layer are alive."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
sizes = [784] + [1024] * 6 + [10]
N = 2048
B = 4 / 2**20                      # MB per float32
L = len(sizes) - 1
par = [(sizes[l] * sizes[l + 1] + sizes[l + 1]) * B for l in range(L)]
P = sum(par)
stored = []                         # per layer: activations kept for backward
for l in range(L):
    keep = N * sizes[l] * B         # input to the layer
    if l < L - 1:
        keep += N * sizes[l + 1] / 2**20   # ReLU mask, 1 byte per unit
    stored.append(keep)

labels, act, grad, infer = [], [], [], []
for l in range(L):                  # forward
    labels.append(f"F{l+1}")
    act.append(sum(stored[: l + 1])); grad.append(0.0)
    infer.append(N * (sizes[l] + sizes[l + 1]) * B)
for l in reversed(range(L)):        # backward: after layer l's gradients are done, free its storage
    labels.append(f"B{l+1}")
    act.append(sum(stored[:l])); grad.append(sum(par[l:]))
    infer.append(np.nan)
act, grad = np.array(act), np.array(grad)
t = np.arange(len(labels))

fig, ax = lm.figure("text", aspect=0.6)
ax.fill_between(t, 0, P, step="mid", color=lm.GRAY, alpha=0.35, lw=0)
ax.fill_between(t, P, P + act, step="mid", color=lm.ACCENT, alpha=0.85, lw=0)
ax.fill_between(t, P + act, P + act + grad, step="mid", color=lm.GOLD, alpha=0.8, lw=0)
ax.step(t[:L], P + np.array(infer[:L]), where="mid", color=lm.CORAL, lw=1.6, ls=(0, (3, 1.5)), zorder=5)
ax.set_xticks(t, labels, fontsize=7.5)
ax.axvline(L - 0.5, color=lm.INK, lw=0.6, ls=":")
ax.text(L / 2 - 0.5, 1.02 * (P + act.max() + 5), "forward pass", ha="center", fontsize=8.5)
ax.text(L + L / 2 - 0.5, 1.02 * (P + act.max() + 5), "backward pass", ha="center", fontsize=8.5)
ax.set_ylabel("memory in use (MB)")
ax.set_ylim(0, (P + act.max()) * 1.15)
ax.set_xlim(-0.5, len(t) - 0.5)
ax.text(len(t) - 0.8, P / 2, "weights and biases", fontsize=8, color=lm.INK, va="center", ha="right")
ax.text(L - 0.7, P + act.max() * 0.45, "stored\nactivations", fontsize=8, color="white", ha="right", va="center")
lm.annotate(ax, "gradients", xy=(len(t) - 1.6, P + act[-2] + grad[-2] * 0.6), xytext=(len(t) - 2.6, P + act.max() * 0.95), color=lm.WARN)
lm.annotate(ax, "inference only (nothing stored)", xy=(2.4, P + infer[2]), xytext=(-0.3, P * 0.42), color=lm.CORAL)
print("params MB", P, "max act MB", act.max(), "infer MB", np.nanmax(infer))
lm.save(fig, __file__, "ch03_memory")
