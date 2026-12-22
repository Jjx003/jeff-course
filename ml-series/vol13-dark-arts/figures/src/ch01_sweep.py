"""Ch 1: a learning-rate sweep on a log grid, and an A/B test done three ways.

Experiments (cached in figures/data/):
  ch01_sweep : the default 2-layer organism at six peak learning rates
               (1e-4 ... 3e-2, a factor ~3 apart), seeds 0 and 1.
  ch01_depth : a 4-layer organism at learning rates 1e-3, 3e-3, 1e-2 (seed 0)
               and 3e-3, 1e-2 (seed 1); and the 2-layer organism trained for
               1.9x as many steps (the same compute by the 6ND rule, since the
               4-layer model has 1.9x the parameters) at 3e-3 (seeds 0, 1) and
               1e-2 (seed 0).
"""
import numpy as np
import ch01_common as C

org = C.org
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def slim(lg):
    lg["train_loss"] = [round(v, 5) for v in lg["train_loss"]]
    for k in ("grad_norm", "update_rms", "lr"):
        lg[k] = [round(v, 6) for v in lg[k]]
    return lg


def sweep_seed(seed):
    cfg = org.Config()
    logs = C.train_many(cfg, [seed] * 6, [seed] * 6, lrs=LRS)
    return [slim(l) for l in logs]


def sweep():
    return (org.cached("ch01_sweep_s0", lambda: sweep_seed(0))
            + org.cached("ch01_sweep_s1", lambda: sweep_seed(1)))


def depth():
    cfg4 = org.Config(n_layer=4)
    deep = C.train_many(cfg4, [0, 0, 0, 1, 1], lrs=[1e-3, 3e-3, 1e-2, 3e-3, 1e-2])
    n2, n4 = org.n_params(org.Config()), org.n_params(cfg4)
    steps = int(round(600 * n4 / n2))
    cfgL = org.Config(steps=steps)
    longer = C.train_many(cfgL, [0, 0, 1], lrs=[3e-3, 1e-2, 3e-3])
    return dict(deep=[slim(l) for l in deep], longer=[slim(l) for l in longer],
                n2=n2, n4=n4, long_steps=steps)


def depth_extra():
    """The 4-layer optimum above sat at the edge of its grid (1e-2), so we
    extend the grid to 3e-2 (seeds 0, 1)."""
    cfg4 = org.Config(n_layer=4)
    return [slim(l) for l in C.train_many(cfg4, [0, 1], lrs=[3e-2, 3e-2])]


def depth_all():
    D = org.cached("ch01_depth", depth)
    D = dict(D)
    D["deep"] = D["deep"] + org.cached("ch01_depth_extra", depth_extra)
    return D


if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("sweep", "both"):
        S = sweep()
        for l in S:
            print("sweep", l["config"], l["final_val"], l["diverged"])
    if what in ("depth", "both"):
        D = org.cached("ch01_depth", depth)
        for l in D["deep"] + D["longer"]:
            print("depth", l["config"], l["final_val"])


def plot_sweep():
    import numpy as np
    import lmstyle as lm
    import ch01_seeds as SD
    lm.setup(accent=C.ACCENT)
    sd = SD.stats()["both"][1]
    S = sweep()
    lr = np.array(LRS)
    v = np.array([[r["final_val"] if not r["diverged"] else np.nan for r in S[i * 6:(i + 1) * 6]]
                  for i in range(2)])                       # (seed, lr)
    fig, (a, b) = lm.figure("wide", aspect=0.36, ncols=2, sharey=True, gridspec_kw=dict(wspace=0.12))
    # (a) the colleague's grid
    a.plot(lr[:4], v[0, :4], color=lm.ACCENT, marker="o", ms=4.5, lw=1.5)
    a.set_xscale("log")
    a.set_xlim(5e-5, 6e-2)
    a.axvspan(5e-5, 4.5e-3, color=lm.GOLD, alpha=0.10, lw=0)
    a.text(7e-5, 2.02, "the grid tried", color="#8a6a10", fontsize=8, va="bottom")
    lm.annotate(a, "best point is\nat the edge", xy=(3e-3, v[0, 3]), xytext=(5.5e-3, v[0, 3] + 0.35),
                color=lm.CORAL)
    a.set_xlabel("peak learning rate")
    a.set_ylabel("final validation loss")
    a.set_title("(a) what the colleague saw", loc="left")
    # (b) full grid, two seeds
    m = np.nanmean(v, axis=0)
    b.axvspan(5e-5, 4.5e-3, color=lm.GOLD, alpha=0.10, lw=0)
    b.plot(lr, m, color=lm.ACCENT, lw=1.5, zorder=2)
    for s, mk in ((0, "o"), (1, "s")):
        b.scatter(lr, v[s], color=lm.ACCENT, marker=mk, s=16, zorder=3, edgecolor="white", linewidth=0.5,
                  label=f"seed {s}")
    for i in range(6):
        if np.isnan(v[:, i]).any():
            b.scatter([lr[i]], [np.nanmax(v) + 0.05], marker="x", color=lm.CORAL, s=30)
    ib = int(np.nanargmin(m))
    b.errorbar(lr[ib] * 1.18, m[ib], yerr=2 * sd, color=lm.GRAY, capsize=2.5, lw=1)
    b.text(lr[ib] * 1.4, m[ib] - 0.035, r"$\pm2\sigma_{\mathrm{seed}}$", color="#777777", fontsize=7.5,
           va="center", ha="left")
    b.set_xscale("log")
    b.set_xlim(5e-5, 6e-2)
    b.set_xlabel("peak learning rate")
    b.set_title("(b) the grid extended", loc="left")
    b.legend(loc="upper center", fontsize=7.5, handletextpad=0.2)
    lm.save(fig, __file__, "ch01_sweep")


def plot_curves():
    import numpy as np
    import lmstyle as lm
    lm.setup(accent=C.ACCENT)
    S = sweep()[:6]
    pick = [(0, r"(a) lr $10^{-4}$: too small"), (3, r"(b) lr $3\times10^{-3}$: the default"),
            (5, r"(c) lr $3\times10^{-2}$: too large")]
    fig, axs = lm.figure("wide", aspect=0.5, nrows=2, ncols=3, sharex=True,
                         gridspec_kw=dict(hspace=0.15, wspace=0.12, height_ratios=[1.6, 1]))
    k = 25
    for j, (i, title) in enumerate(pick):
        r = S[i]
        tl = np.array(r["train_loss"]); gn = np.array(r["grad_norm"])
        top, bot = axs[0, j], axs[1, j]
        top.plot(np.arange(len(tl)), tl, color=lm.GRAY, lw=0.5, alpha=0.45)
        sm = np.convolve(tl, np.ones(k) / k, mode="valid")
        top.plot(np.arange(len(sm)) + k // 2, sm, color=lm.ACCENT, lw=1.4)
        top.plot(r["eval_step"], r["val_loss"], color=lm.CORAL, lw=1.3, marker="o", ms=2)
        top.set_ylim(1.9, 4.0)
        top.set_title(title, loc="left", fontsize=8.5)
        bot.plot(np.arange(len(gn)), gn, color=lm.PURPLE, lw=0.7)
        bot.set_yscale("log")
        bot.set_ylim(0.05, 5)
        bot.axhline(1.0, color=lm.GRAY, lw=0.7, ls=(0, (3, 3)))
        bot.set_xlabel("training step")
        if j > 0:
            top.set_yticklabels([]); bot.set_yticklabels([])
    axs[0, 0].set_ylabel("loss")
    axs[1, 0].set_ylabel("gradient norm")
    axs[0, 0].text(590, 3.45, "training (raw and\n25-step average)", color=lm.ACCENT, fontsize=7, ha="right")
    axs[0, 0].text(590, 3.2, "validation", color=lm.CORAL, fontsize=7, ha="right")
    axs[1, 2].text(590, 1.15, "clip threshold", color="#777777", fontsize=7, ha="right", va="bottom")
    lm.save(fig, __file__, "ch01_curves")


def plot_ab():
    import numpy as np
    import lmstyle as lm
    import ch01_seeds as SD
    lm.setup(accent=C.ACCENT)
    sd = SD.stats()["both"][1]
    S = sweep()
    D = depth_all()
    ratio = D["n4"] / D["n2"]
    fig, (a, b) = lm.figure("wide", aspect=0.38, ncols=2, gridspec_kw=dict(wspace=0.3))
    # (a) final loss vs lr for both depths
    two = {}
    for r in S:
        two.setdefault(r["config"]["lr"], []).append(r["final_val"])
    four = {}
    for r in D["deep"]:
        four.setdefault(r["config"]["lr"], []).append(r["final_val"])
    for dct, col, name in ((two, lm.ACCENT, "2 blocks"), (four, lm.CORAL, "4 blocks")):
        lrs = sorted(l for l in dct if 5e-4 < l < 2e-2)
        means = [np.mean(dct[l]) for l in lrs]
        a.plot(lrs, means, color=col, lw=1.5, marker="o", ms=3.5)
        for l in lrs:
            a.scatter([l] * len(dct[l]), dct[l], color=col, s=9, alpha=0.6, zorder=3)
        a.text(lrs[-1] * 1.15, means[-1], name, color=col, fontsize=8, va="center")
    a.axvline(3e-3, color=lm.GRAY, lw=0.7, ls=(0, (3, 3)))
    a.set_xscale("log")
    a.set_xlim(7e-4, 2.5e-2)
    a.set_xlabel("peak learning rate")
    a.set_ylabel("final validation loss")
    a.set_title("(a) at 600 steps", loc="left")
    # (b) loss against compute
    def best(logs):
        by = {}
        for r in logs:
            by.setdefault(r["config"]["lr"], []).append(r)
        lr_b = min(by, key=lambda l: np.mean([r["final_val"] for r in by[l]]))
        return lr_b, by[lr_b]
    lr2, r2 = best([r for r in S if 5e-4 < r["config"]["lr"] < 2e-2])
    lr4, r4 = best(D["deep"])
    lrl, rl = best(D["longer"])
    for runs, scale, col, name, dy in ((r2, 1.0, lm.ACCENT, "2 blocks, 600 steps", -0.07),
                                       (r4, ratio, lm.CORAL, "4 blocks, 600 steps", 0.0),
                                       (rl, 1.0, lm.GREEN, f"2 blocks, {D['long_steps']} steps", 0.0)):
        for r in runs:
            x = np.array(r["eval_step"]) * scale / 600
            b.plot(x, r["val_loss"], color=col, lw=1.2, alpha=0.9)
        yend = np.mean([r["val_loss"][-1] for r in runs])
        if dy:   # the short 2-block run ends among the other curves: label it from below
            b.annotate(name.replace(", ", ",\n"), xy=(x[-1], yend), xytext=(x[-1] - 0.2, 1.83), color=col, fontsize=7.5,
                       ha="right", va="center",
                       arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, shrinkA=1, shrinkB=2))
        else:
            b.text(x[-1] + 0.04, yend, name, color=col, fontsize=7.5, va="center")
    b.set_xlim(0, 3.0)
    b.set_ylim(1.72, 2.75)
    b.set_xlabel("training compute (default run = 1)")
    b.set_ylabel("validation loss")
    b.set_title("(b) at equal compute", loc="left")
    lm.save(fig, __file__, "ch01_ab")


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    plot_sweep()
    plot_curves()
    plot_ab()
