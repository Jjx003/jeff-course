"""Chapter 4, Section 1: memory over one training step (a bookkeeping model).

A GPT-2-XL-shaped model: L = 48 layers, width d = 1600, h = 25 heads,
vocabulary 50257, 1024 learned positions -> N = 1.558e9 parameters.
Mixed-precision Adam: bf16 weights (2N bytes) and fp32 master + Adam m, v
(12N bytes) persist all the time; bf16 gradients (2 bytes per parameter)
appear layer by layer during the backward pass and are freed after the
optimizer step.  Activations: micro-batch b = 4 sequences of s = 1024 tokens,
s*b*d*(34 + 5 h s / d) bytes per layer (Korthikanti et al. 2022 accounting),
stored during the forward pass and freed in reverse order during backward.
Embedding/logit activations and temporary buffers are ignored.
Time axis: one unit per layer forward, two per layer backward.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
L, d, h, V, npos, s, b = 48, 1600, 25, 50257, 1024, 1024, 4
per_block = 12 * d * d + 13 * d
N = L * per_block + V * d + npos * d + 2 * d
act_layer = s * b * d * (34 + 5 * h * s / d)       # bytes
G = 1e9
W, OPT = 2 * N / G, 12 * N / G
emb_grad = 2 * (V * d + npos * d + 2 * d) / G

t, acts, grads = [0.0], [0.0], [0.0]
# forward: one time unit per layer
for l in range(L):
    t.append(t[-1] + 1); acts.append(acts[-1] + act_layer / G); grads.append(0.0)
t_fwd = t[-1]
# backward: two units per layer
for l in range(L):
    t.append(t[-1] + 2); acts.append(acts[-1] - act_layer / G)
    grads.append(grads[-1] + 2 * per_block / G)
grads[-1] += emb_grad
t_bwd = t[-1]
# optimizer step (memory-bound; drawn 6 units wide), then gradients freed
t.append(t[-1] + 6); acts.append(0.0); grads.append(grads[-1])
t_opt = t[-1]
t.append(t[-1] + 0.001); acts.append(0.0); grads.append(0.0)
t.append(t[-1] + 4); acts.append(0.0); grads.append(0.0)
t, acts, grads = map(np.array, (t, acts, grads))

fig, ax = lm.figure("wide", aspect=0.42)
c_w, c_o, c_g, c_a = "#B7BCC4", lm.PURPLE, lm.GOLD, lm.BLUE
base = np.zeros_like(t)
layers = [(W * np.ones_like(t), c_w, "bf16 weights"),
          (OPT * np.ones_like(t), c_o, "fp32 master weights + Adam $m$, $v$"),
          (grads, c_g, "gradients"),
          (acts, c_a, "stored activations")]
for y, c, lab in layers:
    ax.fill_between(t, base, base + y, color=c, alpha=0.85 if c != c_w else 1, lw=0)
    base = base + y
ax.plot(t, base, color=lm.INK, lw=0.8)

peak = base.max(); ipk = base.argmax()
ax.annotate(f"peak: {peak:.0f} GB", xy=(t[ipk], peak), xytext=(t[ipk] + 30, peak + 3),
            fontsize=8.5, color=lm.INK,
            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.8, shrinkA=2, shrinkB=2))
# labels inside bands
ax.text(4, W / 2, f"bf16 weights  {W:.1f} GB", fontsize=7.6, va="center", color="#444444")
ax.text(4, W + OPT / 2, f"fp32 master weights + Adam $m$, $v$   {OPT:.1f} GB",
        fontsize=7.8, va="center", color="white")
ax.text(t_fwd * 0.55, W + OPT + acts.max() * 0.30, "stored\nactivations", fontsize=8.2,
        ha="center", va="center", color="white")
ax.text(t_bwd - 16, W + OPT + grads[-3] / 2 + 0.2, "gradients", fontsize=7.8, ha="right",
        va="center", color="#5a4300")
# phase markers
ymax = peak * 1.18
for x0, x1, lab in [(0, t_fwd, "forward pass"), (t_fwd, t_bwd, "backward pass"),
                    (t_bwd, t_opt, "")]:
    ax.annotate("", xy=(x0, ymax), xytext=(x1, ymax),
                arrowprops=dict(arrowstyle="<->", color="#777777", lw=0.7))
    ax.text((x0 + x1) / 2, ymax + 1.0, lab, ha="center", va="bottom", fontsize=8, color="#555555")
ax.text(t_opt + 1.5, ymax, "optimizer\nstep", ha="left", va="center", fontsize=7.6, color="#555555")
for x in (t_fwd, t_bwd):
    ax.axvline(x, color="#999999", lw=0.6, ls=":", zorder=0)
ax.set_xlim(0, t[-1])
ax.set_ylim(0, ymax + 6)
ax.set_xticks([])
ax.set_xlabel("time during one training step $\\rightarrow$")
ax.set_ylabel("GPU memory (GB)")
lm.save(fig, __file__, "ch04_timeline")
print("N", N, "peak", peak, "acts", acts.max(), "W", W, "OPT", OPT)
