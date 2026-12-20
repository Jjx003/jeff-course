"""Chapter 4: loss spikes.
  ch04_entropy   (margin) attention weights softmax(s * z) over 16 keys for
                 one fixed random logit vector z ~ N(0, 1), at three scales s:
                 as logits grow, attention collapses onto one key.
  ch04_incident  a STAGED incident on the toy model (ch04_toylib, width 256,
                 Adam, LR 3e-3 after a 50-step warmup, gradient clipping at
                 global norm 1.0, checkpoints every 100 steps). For steps
                 700-749 we deliberately feed a corrupted shard (one short
                 passage repeated). The incident run spikes; the fix rewinds
                 to the step-700 checkpoint (weights, Adam state, data RNG)
                 and skips the bad batches.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch04_toylib as toy

lm.setup(accent="4A235A")
A = lm.ACCENT

# ------------------------------------------------------------ entropy collapse
z = np.random.default_rng(4).standard_normal(16)
fig, axes = plt.subplots(3, 1, figsize=(lm.WIDTHS["margin"], 2.3), sharex=True,
                         gridspec_kw=dict(hspace=0.55))
for ax, s in zip(axes, [1, 4, 16]):
    p = np.exp(s * z - (s * z).max()); p /= p.sum()
    H = -(p * np.log(p + 1e-30)).sum()
    ax.bar(np.arange(16), p, color=A if s < 16 else lm.CORAL, width=0.75)
    ax.set_ylim(0, 1.05); ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"], fontsize=6.5)
    ax.set_title(f"logits $\\times{s}$:  entropy {H:.2f}", fontsize=7, loc="left", pad=2)
    ax.tick_params(axis="x", labelsize=6.5)
    print("scale", s, "entropy", H, "max weight", p.max())
axes[-1].set_xticks([0, 15]); axes[-1].set_xticklabels(["key 1", "key 16"])
lm.save(fig, __file__, "ch04_entropy")

# ------------------------------------------------------------ staged incident
arr, _ = toy.data()
BAD = (700, 750)
LR, CLIP, D, STEPS = 3e-3, 1.0, 256, 1100


def bad_batch(rng, B, start=123456):
    s = start + rng.integers(0, 200, B)          # a ~200-character passage, over and over
    return arr[s[:, None] + np.arange(toy.K)], arr[s + toy.K]


def run(steps, corrupt=True, resume=None):
    if resume is None:
        rng = np.random.default_rng(0)
        P, mult = toy.init(D, rng)
        opt = toy.Adam(P, mult); t0 = 0
    else:
        P, opt, rng, t0 = copy.deepcopy(resume)
    Xv, Yv = toy.batch(np.random.default_rng(5), 2048, "val")
    log, ckpts = [], {}
    for t in range(t0 + 1, steps + 1):
        X, Y = toy.batch(rng, 128)                # always draw, so the stream stays aligned
        if BAD[0] <= t < BAD[1]:
            if corrupt:
                X, Y = bad_batch(rng, 128)
            else:
                continue                           # skip the bad batches entirely
        loss, G, _ = toy.loss_grad(P, X, Y)
        g = toy.global_norm(G)
        if g > CLIP:
            for k in G:
                G[k] *= CLIP / g
        opt.step(P, G, LR * min(1.0, t / 50))
        v = toy.loss_grad(P, Xv, Yv, need_grad=False) if t % 10 == 0 else np.nan
        log.append((t, v, g))
        if t % 100 == 0:
            ckpts[t] = copy.deepcopy((P, opt, rng, t))
    return np.array(log), ckpts


inc, ck = run(STEPS, corrupt=True)
fix, _ = run(STEPS, corrupt=False, resume=ck[700])
vi = inc[~np.isnan(inc[:, 1])]; vf = fix[~np.isnan(fix[:, 1])]
print("incident val around shard:", np.round(vi[(vi[:, 0] >= 690) & (vi[:, 0] <= 820), 1], 2))
print("fixed val:", np.round(vf[(vf[:, 0] <= 820)][:13, 1], 2))
print("end: incident", vi[-1, 1], "fixed", vf[-1, 1])
print("max grad norm incident", inc[:, 2].max(), "at", inc[np.argmax(inc[:, 2]), 0])

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.0), sharex=True,
                              gridspec_kw=dict(hspace=0.25, height_ratios=[1.4, 1]))
ax.axvspan(*BAD, color=lm.CORAL, alpha=0.1, lw=0)
ax2.axvspan(*BAD, color=lm.CORAL, alpha=0.1, lw=0)
ax.plot(vi[:, 0], vi[:, 1], color=lm.CORAL, lw=1.4)
ax.plot(vf[:, 0], vf[:, 1], color=A, lw=1.6)
for c in range(100, STEPS + 1, 100):
    ax.plot([c], [1.72], marker="|", color=lm.GRAY, ms=5)
ax.text(108, 1.76, "checkpoints", color=lm.GRAY, fontsize=7)
lm.annotate(ax, "corrupted shard:\nloss spikes", xy=(745, vi[vi[:, 0] == 740][0, 1]), xytext=(380, 3.3),
            color=lm.CORAL)
lm.annotate(ax, "rewind to step 700,\nskip the shard", xy=(780, vf[vf[:, 0] == 780][0, 1]),
            xytext=(850, 2.9), color=A)
ax.set_ylim(1.65, 4.4); ax.set_ylabel("validation loss", labelpad=1)
ax.set_title("(a) loss", fontsize=8.5, loc="left")
ax2.plot(inc[:, 0], inc[:, 2], color=lm.CORAL, lw=0.6)
ax2.plot(fix[:, 0], fix[:, 2], color=A, lw=0.6, alpha=0.8)
ax2.axhline(CLIP, color=lm.INK, lw=0.7, ls=(0, (3, 2)))
ax2.text(15, CLIP * 0.42, "clipping threshold (dashed)", fontsize=7, ha="left", va="top", color=lm.INK)
ax2.set_yscale("log"); ax2.set_ylim(0.05, 20)
ax2.set_ylabel("gradient norm", labelpad=1); ax2.set_xlabel("step", labelpad=1)
ax2.set_title("(b) gradient norm before clipping", fontsize=8.5, loc="left")
ax2.set_xlim(0, STEPS)
lm.save(fig, __file__, "ch04_incident")
