"""Ch 3: the weight-decay thermostat on the organism, and L2-inside-Adam.

Figure: ch03_thermo (weight RMS at constant LR for five (lr, wd) pairs, with
the noise-dominated prediction). Experiment: ch03_lab.exp_thermo (cached JSON).
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch03_lab as L  # noqa: E402
import lmstyle as lm  # noqa: E402

org = L.org
lm.setup(accent="9A6B12")
KEY = "b1.fc"


def predicted(cfg, lr, wd, s0, steps):
    """Iterate s_k = (1 - eta_k wd)^2 s_{k-1} + eta_k^2 with the run's schedule."""
    s, out = s0, [s0]
    c = cfg.replace(lr=lr)
    for k in range(steps):
        e = org.lr_at(c, k)
        s = (1 - e * wd) ** 2 * s + e ** 2
        out.append(s)
    return np.sqrt(np.array(out))


# ---------------------------------------------------------------- thermostat
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter  # noqa: E402

T = org.cached("ch03_thermo", L.exp_thermo)
cfg = L.BASE.replace(schedule="constant")
names = list(T["runs"][0]["norms"].keys())
plain = FuncFormatter(lambda v, _: f"{v:g}")
fig, axs = lm.figure("wide", aspect=0.38, ncols=2, gridspec_kw=dict(width_ratios=[1.35, 1]))
cols = [lm.GRAY, lm.GREEN, lm.CORAL, lm.PURPLE, lm.BLUE]
ax = axs[0]
allx, ally, labels = [], [], []
for (lr, wd), r, c in zip(T["pairs"], T["runs"], cols):
    st = np.array(r["norm_step"])
    meas = np.median(np.array([r["norms"][k] for k in names]), axis=0)
    preds = np.array([predicted(cfg, lr, wd, r["norms"][k][0] ** 2, cfg.steps) for k in names])
    pr = np.median(preds, axis=0)
    ax.plot(np.arange(cfg.steps + 1), pr, color=c, lw=0.9, ls=(0, (3, 2)))
    ax.plot(st, meas, color=c, lw=1.8)
    lab = rf"$\eta={lr * 1e3:g}\times10^{{-3}},\ \lambda={wd:g}$"
    labels.append([meas[-1], lab, c])
    fin = [r["norms"][k][-1] for k in names]
    pfin = preds[:, -1]
    axs[1].scatter(pfin, fin, s=14, color=c, alpha=0.85, lw=0)
    allx += list(pfin); ally += list(fin)
    print(f"thermo lr={lr} wd={wd}: median rms end {meas[-1]:.4f}, median predicted {pr[-1]:.4f}, "
          f"sqrt(eta/2wd)={np.sqrt(lr / (2 * wd)):.4f}, final val {r['final_val']:.4f}; ratio meas/pred per matrix: "
          + ", ".join(f"{k}={a / b:.2f}" for k, a, b in zip(names, fin, pfin)))
labels.sort(key=lambda t: t[0])
for i in range(1, len(labels)):          # keep labels at least 0.07 decades apart
    if np.log10(labels[i][0] / labels[i - 1][0]) < 0.07:
        labels[i][0] = labels[i - 1][0] * 10 ** 0.07
for y, lab, c in labels:
    ax.text(cfg.steps + 8, y, lab, color=c, fontsize=7.5, va="center")
ax.set_xlim(0, cfg.steps); ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1]))
ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(plain)
ax.set_xlabel("step"); ax.set_ylabel("weight RMS (median of 11 matrices)")
ax.set_title("(a) during training", loc="left")
ax = axs[1]
lo, hi = 0.003, 0.15
ax.plot([lo, hi], [lo, hi], color=lm.GRAY, lw=0.8)
for f in (0.5, 2):
    ax.plot([lo, hi], [lo * f, hi * f], color=lm.GRAY, lw=0.6, ls=(0, (2, 2)))
ax.text(0.0042, 0.0115, r"$\times2$", color=lm.GRAY, fontsize=7.5)
ax.text(0.075, 0.021, r"$\times\frac{1}{2}$", color=lm.GRAY, fontsize=7.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
for a in (ax.xaxis, ax.yaxis):
    a.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.05, 0.1])); a.set_minor_locator(NullLocator())
    a.set_major_formatter(plain)
ax.set_xlabel("predicted RMS at step 600"); ax.set_ylabel("measured RMS at step 600")
ax.set_title("(b) every matrix, every run", loc="left")
ax.set_aspect("equal")
r = np.log(np.array(ally) / np.array(allx))
print("scatter: median ratio %.2f, frac within x2: %.2f, min %.2f max %.2f" % (np.exp(np.median(r)), np.mean(np.abs(r) < np.log(2)), np.exp(r.min()), np.exp(r.max())))
fig.tight_layout(w_pad=2.5)
lm.save(fig, __file__, "ch03_thermo")
