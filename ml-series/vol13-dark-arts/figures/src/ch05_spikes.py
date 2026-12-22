"""Figures: instabilities of the default organism at high learning rates.
ch05_spikes_lr: final validation loss vs learning rate for plain, bare-cosine
QK-norm, QK-norm with a learnable temperature, and z-loss.
ch05_spikes_trace: attention-logit size, attention entropy and log Z during training."""
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch05_lib as L  # noqa: E402
import lmstyle as lm  # noqa: E402
import numpy as np  # noqa: E402

# Plot from the cached sweeps; only if nothing is cached at all, run them
# (about an hour of CPU at this size).
res, qkg = L.load("spikes"), L.load("qkg")
if not res and not qkg:
    res = L.sweep("spikes", L.spike_runs())
    L.use_learned_qk_gain(True)
    qkg = L.sweep("qkg", L.qkg_runs())
res.update(qkg)
lm.setup(accent=L.ACCENT)
LRS = [3e-3, 1e-2, 3e-2, 1e-1]
VAR = [("base", "plain", lm.ACCENT), ("qk", "QK-norm,\nbare cosine", lm.GRAY),
       ("qkg", "QK-norm,\nlearned temp.", lm.BLUE), ("z", r"plain + z-loss", lm.CORAL)]
TOP = 3.4

fig, ax = lm.figure("text", aspect=0.62)
for key, name, col in VAR:
    xs, ys = [], []
    for lr in LRS:
        r = res.get(f"{key}_lr{lr:g}_s0")
        if r is None:
            continue
        if r["diverged"] or not math.isfinite(r["final_val"]) or r["final_val"] > TOP:
            ax.plot([lr], [TOP - 0.02], marker="x", color=col, ms=7, mew=2, clip_on=False)
        else:
            xs.append(lr); ys.append(r["final_val"])
        others = [res[k]["final_val"] for k in res if k.startswith(f"{key}_lr{lr:g}_s") and k != f"{key}_lr{lr:g}_s0"]
        if others and xs and xs[-1] == lr:
            vals = others + [r["final_val"]]
            ax.plot([lr] * 2, [min(vals), max(vals)], color=col, lw=4, alpha=0.35, solid_capstyle="butt")
    ls = "--" if key == "z" else "-"
    ax.plot(xs, ys, ls=ls, marker="o", color=col, ms=4, lw=1.5)
    if xs:
        ax.text(xs[-1] * 1.1, ys[-1], name, color=col, fontsize=8, va="center", linespacing=0.95)
ax.set_xscale("log")
ax.set_xticks(LRS, [r"$3{\times}10^{-3}$", r"$10^{-2}$", r"$3{\times}10^{-2}$", r"$10^{-1}$"])
ax.minorticks_off()
ax.set_xlim(2.2e-3, 1.4e-1)
ax.set_xlabel(r"peak learning rate $\eta$")
ax.set_ylabel("final validation loss (nats/char)")
lm.save(fig, __file__, "ch05_spikes_lr")

# ---------------- traces ----------------
fig, axes = lm.figure("wide", aspect=0.33, ncols=3)
fig.subplots_adjust(wspace=0.42)
TR = [("base_lr0.003_s0", r"plain, $3{\times}10^{-3}$", lm.GRAY, "-"),
      ("base_lr0.03_s0", r"plain, $3{\times}10^{-2}$", lm.ACCENT, "-"),
      ("qkg_lr0.03_s0", r"QK-norm (learned temp.), $3{\times}10^{-2}$", lm.BLUE, "-"),
      ("z_lr0.03_s0", r"z-loss, $3{\times}10^{-2}$", lm.CORAL, "--")]
for key, name, col, ls in TR:
    r = res.get(key)
    if r is None:
        continue
    t = r["trace"]
    st = np.array(t["eval_step"])
    axes[0].plot(st, [max(a) for a in t["attn_logit_max"]], color=col, ls=ls, lw=1.5, label=name)
    axes[1].plot(st, [np.mean(a) for a in t["attn_entropy"]], color=col, ls=ls, lw=1.5)
    axes[2].plot(st, t["logz_mean"], color=col, ls=ls, lw=1.5)
axes[2].axhline(np.log(49), color=lm.GRAY, lw=0.8, ls=":")
axes[2].text(600, np.log(49) + 0.05, r"$\ln 49$ (uniform)", color=lm.GRAY, fontsize=7.5, ha="right", va="bottom")
axes[0].set_yscale("log")
axes[0].set_ylabel("largest attention logit")
axes[1].set_ylabel("mean attention entropy (nats)")
axes[2].set_ylabel(r"mean $\log Z$ of output logits")
for a, t in zip(axes, ["(a) attention logits", "(b) attention entropy", r"(c) output level $\log Z$"]):
    a.set_xlabel("step")
    a.set_title(t, loc="left")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.75, -0.28), ncol=4, fontsize=7.5, handlelength=1.8)
lm.save(fig, __file__, "ch05_spikes_trace")
