"""Chapter 3: a small MLP trained on synthetic data (a random 'teacher'
network), in several precisions, all emulated exactly in NumPy.

  ch03_magnitudes.pdf  where weights, activations and gradients live (fp32 run)
  ch03_lossscale.pdf   dynamic loss scaling in an fp16 run
  ch03_swamp.pdf       storing weights in bf16 vs an fp32 master copy
"""
import os
import sys
import pathlib

# The matrices are tiny; BLAS threading only adds overhead (and is very slow
# on a busy machine). Results do not depend on this setting.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lmstyle as lm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from ch03_formats import quantize  # noqa: E402

lm.setup(accent="424949")
D, H, B = 16, 64, 256
_t = np.random.default_rng(0)
T1 = _t.standard_normal((D, 32)) / np.sqrt(D)
T2 = _t.standard_normal((32, 1)) / np.sqrt(32) * 2


def target(x):
    return np.tanh(x @ T1) @ T2


def init():
    r = np.random.default_rng(1)
    return [r.standard_normal((D, H)) / np.sqrt(D), np.zeros(H),
            r.standard_normal((H, H)) / np.sqrt(H), np.zeros(H),
            r.standard_normal((H, 1)) / np.sqrt(H), np.zeros(1)]


def fwd_bwd(P, x, y, q, S=1.0):
    """Forward + backward with every op's output rounded by q (identity for
    fp32). Backward is run on S times the loss."""
    W1, b1, W2, b2, W3, b3 = [q(p) for p in P]
    x = q(x)
    a1 = q(x @ W1 + b1); h1 = q(np.tanh(a1))
    a2 = q(h1 @ W2 + b2); h2 = q(np.tanh(a2))
    yh = q(h2 @ W3 + b3)
    L = 0.5 * np.mean((yh - y) ** 2)
    with np.errstate(over="ignore", invalid="ignore"):
        dy = q(S * (yh - y) / len(x))
        g3 = q(h2.T @ dy); gb3 = q(dy.sum(0)); dh2 = q(dy @ W3.T); da2 = q(dh2 * (1 - h2 ** 2))
        g2 = q(h1.T @ da2); gb2 = q(da2.sum(0)); dh1 = q(da2 @ W2.T); da1 = q(dh1 * (1 - h1 ** 2))
        g1 = q(x.T @ da1); gb1 = q(da1.sum(0))
    return L, [g1, gb1, g2, gb2, g3, gb3], dict(a=[a1, a2], da=[da1, da2], W=[W1, W2, W3])


def lr_at(t, steps, lr0=3e-3, lr1=1e-5):
    return lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * t / steps))


def q16(a):
    with np.errstate(over="ignore"):
        return np.asarray(a).astype(np.float16).astype(np.float64)


def qb16(a):
    return quantize(a, "bf16")


def ident(a):
    """Round to fp32 (used for fp32 tensors, master weights and Adam state)."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def adam_run(mode, steps, snap_at=None):
    """mode: fp32 | mixed (bf16 compute, fp32 master) | bf16w (weights stored
    in bf16, round to nearest) | sr (bf16 weights, stochastic rounding)."""
    rng = np.random.default_rng(2)
    srng = np.random.default_rng(5)
    P = init()
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    q = ident if mode == "fp32" else qb16
    losses, lost, snap = [], [], None
    for t in range(1, steps + 1):
        x = rng.standard_normal((B, D)); y = target(x)
        L, G, aux = fwd_bwd(P, x, y, q)
        losses.append(L)
        if snap_at == t:
            snap = dict(W=[P[0], P[2], P[4]], a=aux["a"], g=[G[0], G[2], G[4]], da=aux["da"])
        lr = lr_at(t, steps)
        nlost = ntot = 0
        for i in range(len(P)):
            m[i] = 0.9 * m[i] + 0.1 * G[i]
            v[i] = 0.999 * v[i] + 0.001 * G[i] ** 2
            new = P[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if mode == "bf16w":
                new = quantize(new, "bf16")
                nlost += np.sum(new == P[i]); ntot += new.size
            elif mode == "sr":
                new = quantize(new, "bf16", mode="stochastic", rng=srng)
            else:                          # fp32 / mixed: an fp32 master copy
                new = ident(new)
            m[i], v[i] = ident(m[i]), ident(v[i])   # Adam moments kept in fp32
            P[i] = new
        if mode == "bf16w":
            lost.append(nlost / ntot)
    return np.array(losses), np.array(lost), snap


def smooth(y, k=100):
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.arange(k, len(y) + 1), out


STEPS = 5000
runs = {}
for mode in ["fp32", "mixed", "bf16w", "sr"]:
    runs[mode] = adam_run(mode, STEPS, snap_at=2500 if mode == "fp32" else None)
    print(mode, "final loss (mean last 200)", np.mean(runs[mode][0][-200:]))

# ---------------------------------------------------------------- magnitudes
snap = runs["fp32"][2]
groups = [("weights", np.concatenate([w.ravel() for w in snap["W"]]), lm.BLUE),
          ("activations", np.concatenate([a.ravel() for a in snap["a"]]), lm.GREEN),
          ("weight gradients", np.concatenate([g.ravel() for g in snap["g"]]), lm.PURPLE),
          ("activation gradients", np.concatenate([g.ravel() for g in snap["da"]]), lm.CORAL)]
fig, ax = lm.figure("text", aspect=0.66)
bins = np.linspace(-34, 6, 121)
for k, (name, vals, c) in enumerate(groups):
    lv = np.log2(np.abs(vals[vals != 0]))
    h, _ = np.histogram(lv, bins=bins)
    h = h / h.max() * 0.82
    base = 3 - k
    ax.fill_between(0.5 * (bins[1:] + bins[:-1]), base, base + h, step="mid", color=c, alpha=0.55, lw=0)
    ax.plot(0.5 * (bins[1:] + bins[:-1]), base + h, drawstyle="steps-mid", color=c, lw=0.8)
    ax.text(-33.5, base + 0.3, name, color=c, fontsize=8.5, va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9))
    print(name, "frac below 2^-14: %.3f, below 2^-25: %.4f" % (np.mean(lv < -14), np.mean(lv < -25)))
ax.axvspan(-14, np.log2(65504), color=lm.GOLD, alpha=0.10, lw=0)
ax.axvspan(-25, -14, color=lm.GOLD, alpha=0.05, lw=0)
ax.axvline(-25, color=lm.WARN, lw=0.8, ls="--")
ax.axvline(-14, color=lm.WARN, lw=0.8)
ax.axvline(np.log2(65504), color=lm.WARN, lw=0.8)
ax.text(-4.5, 4.25, "fp16 normal range", color=lm.WARN, fontsize=8, ha="center")
ax.text(-19.5, 4.25, "fp16 subnormals", color=lm.WARN, fontsize=8, ha="center")
ax.text(-29.5, 4.25, "fp16: zero", color=lm.WARN, fontsize=8, ha="center")
ax.annotate("", xy=(-34, -0.45), xytext=(6, -0.45), annotation_clip=False,
            arrowprops=dict(arrowstyle="<->", color=lm.CORAL, lw=0.8))
ax.text(-14, -0.62, r"bf16 covers all of this (and down to $2^{-133}$)", color=lm.CORAL,
        fontsize=8, ha="center", va="top",
        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9))
ax.set_ylim(-1.15, 4.6)
ax.set_xlim(-34, 6)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks(range(-32, 7, 4))
ax.set_xticklabels([rf"$2^{{{k}}}$" for k in range(-32, 7, 4)])
ax.set_xlabel("magnitude (log scale)", labelpad=3)
lm.save(fig, __file__, "ch03_magnitudes")

# ---------------------------------------------------------------- loss scaling (fp16 run)
steps = 4000
rng = np.random.default_rng(2)
P = init()
m = [np.zeros_like(p) for p in P]
v = [np.zeros_like(p) for p in P]
S, good, Ss, skips, uf = 2.0 ** 16, 0, [], [], []
for t in range(1, steps + 1):
    x = rng.standard_normal((B, D)); y = target(x)
    L, G, aux = fwd_bwd(P, x, y, q16, S)
    Ss.append(S)
    allg = G + aux["da"]
    if any(not np.all(np.isfinite(g)) for g in allg):
        skips.append((t, S)); S /= 2; good = 0
        continue
    if t % 25 == 0:
        _, Ge, auxe = fwd_bwd(P, x, y, lambda a: a)
        _, G1, aux1 = fwd_bwd(P, x, y, q16, 1.0)
        ex = np.concatenate([g.ravel() for g in Ge + auxe["da"]])
        z1 = np.concatenate([g.ravel() for g in G1 + aux1["da"]])
        nz = ex != 0
        small = np.abs(ex) < 2.0 ** -14        # true value below fp16's normal range
        smallS = np.abs(ex * S) < 2.0 ** -14
        uf.append((t, np.mean((z1 == 0) & nz), np.mean(small & nz), np.mean(smallS & nz)))
    good += 1
    if good >= 100:
        S *= 2; good = 0
    lr = lr_at(t, steps)
    for i in range(len(P)):
        g = ident(G[i]) / S                    # gradients to fp32, then unscale
        m[i] = 0.9 * m[i] + 0.1 * g
        v[i] = 0.999 * v[i] + 0.001 * g ** 2
        m[i], v[i] = ident(m[i]), ident(v[i])       # fp32 Adam moments
        P[i] = ident(P[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8))
print("fp16 run: skipped", len(skips), "steps; final log2 S", np.log2(S))
uf = np.array(uf)
print("S=1: mean frac zero %.4f, frac subnormal-or-zero %.3f; dynamic S: %.5f" %
      (uf[:, 1].mean(), uf[:, 2].mean(), uf[:, 3].mean()))

fig, axes = plt.subplots(2, 1, figsize=(4.6, 3.6), sharex=True,
                         gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.28))
ax = axes[0]
ax.step(np.arange(1, steps + 1), np.log2(Ss), where="post", color=lm.ACCENT, lw=1.2)
sk = np.array(skips)
ax.plot(sk[:, 0], np.log2(sk[:, 1]), "x", color=lm.CORAL, ms=4, mew=1.1)
ax.set_ylabel(r"$\log_2 S$")
ax.set_ylim(15, 25)
lm.annotate(ax, "double $S$ after\n100 clean steps", xy=(350, 19.0), xytext=(700, 16.2))
lm.annotate(ax, "overflow: skip the step,\nhalve $S$", xy=(sk[3, 0], np.log2(sk[3, 1])),
            xytext=(1900, 23.6), color=lm.CORAL)
ax.set_title(r"(a) the loss scale $S$ during an fp16 run", loc="left", fontsize=8.5)
ax = axes[1]
ax.plot(uf[:, 0], 100 * uf[:, 2], color=lm.WARN, lw=1.2)
ax.plot(uf[:, 0], 100 * uf[:, 1], color=lm.CORAL, lw=1.2)
ax.set_yscale("log")
ax.text(3950, 100 * uf[-20:, 2].mean() * 0.45, "below the normal range\n(imprecise or zero)", color=lm.WARN,
        fontsize=7.5, ha="right", va="top")
ax.text(3950, 100 * uf[-20:, 1].mean() * 2.0, "flushed to exactly zero", color=lm.CORAL,
        fontsize=7.5, ha="right", va="bottom")
ax.text(1100, 0.024, "with dynamic $S$: %.3f%% below\nthe normal range, on average" % (100 * uf[:, 3].mean()),
        color=lm.ACCENT, fontsize=7.5, ha="left", va="bottom")
ax.set_ylabel("% of gradient\nentries")
ax.set_xlabel("training step")
ax.set_xlim(0, steps)
ax.set_ylim(0.02, 300)
ax.set_yticks([0.1, 1, 10, 100])
ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.minorticks_off()
ax.set_title(r"(b) what the same gradients would lose in fp16 with $S=1$", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_lossscale")

# ---------------------------------------------------------------- swamping
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.33))
ax = axes[0]
style = {"fp32": (lm.GRAY, 3.0, 0.45, "fp32 throughout"),
         "mixed": (lm.BLUE, 1.2, 1.0, "bf16 compute + fp32 master"),
         "bf16w": (lm.CORAL, 1.3, 1.0, "weights stored in bf16"),
         "sr": (lm.GREEN, 1.0, 0.9, "bf16 weights, stochastic rounding")}
for mode in ["fp32", "mixed", "sr", "bf16w"]:
    c, lw, al, lab = style[mode]
    xs, ys = smooth(runs[mode][0])
    ax.plot(xs, ys, color=c, lw=lw, alpha=al)
ax.set_yscale("log")
ax.set_xlim(0, STEPS)
ax.set_xlabel("training step")
ax.set_ylabel("training loss (smoothed)")
yb = np.mean(runs["bf16w"][0][-200:])
yf = np.mean(runs["fp32"][0][-200:])
ax.text(STEPS * 0.98, yb * 1.32, "weights stored in bf16", color=lm.CORAL, fontsize=7.5, ha="right")
ys_ = np.mean(runs["sr"][0][-200:])
ax.text(STEPS * 0.98, ys_ * 1.55, "stochastic rounding", color=lm.GREEN, fontsize=7.5, ha="right")
ax.text(STEPS * 0.98, yf * 0.66, "fp32, and bf16 compute with\nfp32 master (overlapping)",
        color=lm.BLUE, fontsize=7.5, ha="right", va="top")
ax.set_ylim(1.5e-4, None)
ax.set_title("(a) loss", loc="left", fontsize=8.5)
ax = axes[1]
lost = runs["bf16w"][1]
xs, ys = smooth(lost, 50)
ax.plot(xs, 100 * ys, color=lm.CORAL, lw=1.3)
ax2 = ax.twinx()
ax2.plot(np.arange(1, STEPS + 1), lr_at(np.arange(1, STEPS + 1), STEPS) * 1e3, color=lm.GRAY, lw=1.0, ls="--")
ax2.set_ylabel(r"learning rate ($\times 10^{-3}$)", color=lm.GRAY)
ax2.spines["right"].set_visible(True)
ax2.tick_params(colors=lm.GRAY)
ax.set_ylim(0, 100)
ax.set_xlim(0, STEPS)
ax.set_xlabel("training step")
ax.set_ylabel("% of updates rounded away", color=lm.CORAL)
ax.set_title("(b) bf16 weights: lost updates", loc="left", fontsize=8.5)
print("lost updates: first 500 %.2f, last 500 %.2f" % (lost[:500].mean(), lost[-500:].mean()))
lm.save(fig, __file__, "ch03_swamp")
