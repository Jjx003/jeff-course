"""Chapter 8: the learning-rate range test, and a check of what it predicts.
Synthetic digits (font-rendered, not MNIST), MLP 784-256-128-10, AdamW, B=128.
(a) Range test: lr grows geometrically from 1e-6 to 1 over 300 steps; raw batch
    loss (faint) and its bias-corrected EMA (beta = 0.9).
(b) Short real runs (6 epochs, warmup + cosine) at 13 peak learning rates:
    validation loss at the end, mean of 2 seeds."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, AdamW, standardised_splits, ema, train

lm.setup(accent="283593")
tr, va, te, _ = standardised_splits()
SIZES = [784, 256, 128, 10]

# ---------------- (a) the range test
K, LO, HI, B = 300, 1e-6, 1.0, 128
net = MLP(SIZES, seed=0, out_scale=0.1)
opt = AdamW(net.params)
rng = np.random.default_rng(0)
lrs, losses = [], []
for k in range(K):
    lr = LO * (HI / LO) ** (k / (K - 1))
    idx = rng.choice(len(tr[1]), B, replace=False)
    loss, G = net.loss_grads(tr[0][idx], tr[1][idx])
    if not np.isfinite(loss) or loss > 4 * 2.3026:
        break
    opt.step(net.params, G, lr=lr)
    lrs.append(lr); losses.append(loss)
lrs, losses = np.array(lrs), np.array(losses)
sm = ema(losses, 0.9)
i_min = int(np.argmin(sm))
dl = np.gradient(sm, np.log10(lrs))
i_steep = int(np.argmin(dl[:i_min]))
print(f"stopped after {len(lrs)} steps at lr={lrs[-1]:.3g}")
print(f"min smoothed loss {sm[i_min]:.3f} at lr={lrs[i_min]:.3g}; steepest at lr={lrs[i_steep]:.3g}")
pick = lrs[i_min] / 10
print(f"suggested lr = min/10 = {pick:.3g}")

# ---------------- (b) the check: short real runs
grid = 10.0 ** np.arange(-5, 0.01, 0.4)
final = []
for lr in grid:
    vals = []
    for s in range(2):
        log = train(MLP(SIZES, seed=s, out_scale=0.1), tr, va, lr=lr, epochs=6, warm=40, seed=s)
        v = log["va_loss"][-1] if "diverged" not in log and len(log["va_loss"]) else np.nan
        vals.append(v if np.isfinite(v) else np.nan)
    final.append(np.nanmean(vals) if np.any(np.isfinite(vals)) else np.nan)
    print(f"lr={lr:.2e} val loss {final[-1]:.3f}  ({np.round(vals, 3)})")
final = np.array(final)

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.3))
a1.plot(lrs, losses, color=lm.GRAY, lw=0.6, alpha=0.6)
a1.plot(lrs, sm, color=lm.ACCENT, lw=1.8)
a1.set_xscale("log"); a1.set_xlim(LO, 1.5)
a1.set_ylim(0, 4.6)
a1.set_xlabel("learning rate $\\eta$ (rising every step)")
a1.set_ylabel("training loss")
a1.set_title("(a) one 300-step range test", loc="left", pad=8)
a1.axvspan(lrs[i_steep] / 1.0, lrs[i_min], color=lm.GREEN, alpha=0.10, lw=0)
a1.plot(lrs[i_min], sm[i_min], "o", color=lm.CORAL, ms=4.5, zorder=5)
lm.annotate(a1, "lowest point\n$\\eta\\approx %.2g$" % lrs[i_min], xy=(lrs[i_min], sm[i_min]),
            xytext=(lrs[i_min] * 4, 0.25), color=lm.CORAL)
a1.axvline(pick, color=lm.ACCENT, ls="--", lw=0.9)
a1.text(pick * 0.42, 4.25, "pick: a tenth\nof the lowest point", color=lm.ACCENT, fontsize=7.5, ha="right", va="top")
a1.text(2.2e-6, 1.7, "too small:\nnothing happens", fontsize=7.5, color="#5f646c")
i_peak = int(np.argmax(losses))
a1.text(lrs[i_peak] * 1.25, losses[i_peak], "blows up", fontsize=7.5, color=lm.CORAL, ha="left", va="top")
a1.text(1.0, 1.75, "dead:\nstuck at\n$\\ln 10$", fontsize=7, color="#5f646c", ha="right", va="top")
a1.text(np.sqrt(lrs[i_steep] * lrs[i_min]), 0.18, "fastest\ndescent", fontsize=7, color=lm.GREEN, ha="center")

ok = np.isfinite(final)
a2.plot(grid[ok], final[ok], "-o", color=lm.ACCENT, ms=3.5, lw=1.4)
for g, f in zip(grid[~ok], final[~ok]):
    a2.plot(g, 2.4, "x", color=lm.CORAL, ms=5)
a2.set_xscale("log"); a2.set_xlim(LO, 1.5)
a2.axvline(pick, color=lm.ACCENT, ls="--", lw=0.9)
a2.set_ylim(0, 2.5)
a2.set_xlabel("peak learning rate of a 6-epoch run")
a2.set_ylabel("validation loss after 6 epochs")
a2.set_title("(b) the check: 13 short real runs", loc="left")
best = grid[np.nanargmin(final)]
flat = grid[final <= 1.2 * np.nanmin(final)]
print("flat bottom (within 20% of best):", flat)
a2.plot([flat[0], flat[-1]], [0.06, 0.06], color=lm.GREEN, lw=2.2, solid_capstyle="butt")
a2.text(flat[-1] * 1.6, 0.06, "within 20%\nof the best", color=lm.GREEN, fontsize=7, ha="left", va="center")
a2.text(pick * 0.8, 2.45, "range-test\npick", color=lm.ACCENT, fontsize=7.5, ha="right", va="top")
a2.text(0.9, 2.0, "dead\nnetworks", fontsize=7, color="#5f646c", ha="right", va="top")
print("best grid lr", best)
lm.save(fig, __file__, "ch08_lrtest")
