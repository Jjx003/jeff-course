"""Chapter 4: muP versus standard parametrisation on the toy model.

Uses ch04_toylib (character-level MLP language model, Adam).
  ch04_coordcheck  "coordinate check": how much the hidden pre-activations
                   and the logits change after 3 Adam steps, as a function of
                   width, under SP and muP (same base LR, 2 seeds averaged).
  ch04_mup         learning-rate sweeps (300 steps, warmup 30, validation
                   loss at the end) for widths 64..1024 under SP and muP.
                   Runs in parallel on 4 processes.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from multiprocessing import Pool
import ch04_toylib as toy

LRS = 2.0 ** np.arange(-13, -3)
WIDTHS = [64, 128, 256, 512, 1024]
STEPS = 300


def sweep_job(a):
    param, d, lr = a
    r = toy.train(d, lr, STEPS, param=param, warmup=30, seed=0, eval_every=STEPS)
    ok = len(r["train"]) == STEPS and np.isfinite(r["train"]).all()
    return param, d, lr, (r["val"][-1, 1] if ok else np.nan)


def coord_check(param, d, lr=2.0 ** -7, steps=3, seeds=2):
    out = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        P, mult = toy.init(d, rng, param)
        opt = toy.Adam(P, mult)
        X, _ = toy.batch(np.random.default_rng(99), 64)
        c0 = toy.forward(P, X)
        for _ in range(steps):
            Xt, Yt = toy.batch(rng, 64)
            _, G, _ = toy.loss_grad(P, Xt, Yt)
            opt.step(P, G, lr)
        c1 = toy.forward(P, X)
        out.append([np.sqrt(np.mean((c1[k] - c0[k]) ** 2)) for k in ("a1", "a2", "z")])
    return np.mean(out, 0)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import lmstyle as lm
    lm.setup(accent="4A235A")
    A = lm.ACCENT
    # ------------------------------------------------ coordinate check
    cw = [64, 128, 256, 512, 1024, 2048, 4096]
    cc = {p: np.array([coord_check(p, d) for d in cw]) for p in ("sp", "mup")}
    for p in cc:
        print(p, np.round(cc[p], 3))
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), gridspec_kw=dict(wspace=0.35))
    for ax, j, title in [(axes[0], 1, "(a) hidden pre-activations"), (axes[1], 2, "(b) output logits")]:
        ax.plot(cw, cc["sp"][:, j], "o-", color=lm.CORAL, ms=3.2, lw=1.4)
        ax.plot(cw, cc["mup"][:, j], "o-", color=A, ms=3.2, lw=1.4)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(cw[::2]); ax.set_xticklabels([str(w) for w in cw[::2]])
        ax.set_xlabel("width $d$", labelpad=1)
        ax.set_title(title, fontsize=8.5, loc="left")
    axes[0].set_ylabel("RMS change", labelpad=1)
    axes[0].text(300, cc["sp"][4, 1] * 1.6, "standard", color=lm.CORAL, fontsize=7.5)
    axes[0].text(600, cc["mup"][4, 1] * 0.45, r"$\mu$P", color=A, fontsize=8)
    axes[1].text(256, cc["sp"][4, 2] * 1.7, "standard", color=lm.CORAL, fontsize=7.5)
    axes[1].text(600, cc["mup"][4, 2] * 0.45, r"$\mu$P", color=A, fontsize=8)
    for ax in axes:
        lo, hi = ax.get_ylim(); ax.set_ylim(lo * 0.6, hi * 1.6)
    lm.save(fig, __file__, "ch04_coordcheck")

    # ------------------------------------------------ LR sweeps
    jobs = [(p, d, lr) for p in ("sp", "mup") for d in WIDTHS for lr in LRS]
    jobs.sort(key=lambda j: -j[1])
    with Pool(4) as pool:
        res = pool.map(sweep_job, jobs)
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    shades = [lm.cmap()(x) for x in np.linspace(0.3, 1.0, len(WIDTHS))]
    best = {}
    for ax, p, title in [(axes[0], "sp", "(a) standard parametrisation"),
                         (axes[1], "mup", r"(b) $\mu$P")]:
        for d, col in zip(WIDTHS, shades):
            r = sorted([(x[2], x[3]) for x in res if x[0] == p and x[1] == d])
            lr = np.array([a for a, _ in r]); v = np.array([b for _, b in r])
            ax.plot(np.log2(lr), v, "-", color=col, lw=1.5)
            k = np.nanargmin(v)
            ax.plot(np.log2(lr[k]), v[k], "o", color=col, ms=4.5, zorder=5,
                    markeredgecolor="white", markeredgewidth=0.6)
            print(p, d, "best log2 lr", np.log2(lr[k]), "loss", v[k], np.round(v, 3))
            best[(p, d)] = (np.log2(lr[k]), v[k])
        ax.set_xlabel(r"$\log_2$ (base learning rate)", labelpad=1)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlim(-13.3, -2.6)
    for i, (d, col) in enumerate(zip(WIDTHS, shades)):
        axes[1].text(-2.7, 3.04 - 0.068 * i, f"width {d}", color=col, fontsize=7.5, ha="right",
                     va="top")
    xa = [best[("sp", d)][0] for d in WIDTHS]
    axes[0].annotate("", xy=(min(xa) - 0.1, 1.93), xytext=(max(xa) + 0.1, 1.93),
                     arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=1.0))
    axes[0].text(-13.0, 1.875, "best rate drifts\nlower as width grows", color=lm.CORAL,
                 fontsize=7.5, ha="left", va="bottom")
    axes[0].text(-5.8, 2.5, "at high rates,\nwider is worse", color=lm.INK, fontsize=7.5, ha="right")
    xb = best[("mup", WIDTHS[-1])][0]
    axes[1].axvline(xb, color=lm.CORAL, lw=0.8, ls=":", zorder=0)
    axes[1].text(xb - 1.3, 1.875, "best rate stays put\nfrom width 128 on", color=lm.CORAL,
                 fontsize=7.5, ha="right", va="bottom")
    axes[1].text(-9.2, 2.25, "wider is better\nat every rate", color=lm.INK, fontsize=7.5, ha="right")
    axes[0].set_ylabel("validation loss (nats/char)", labelpad=1)
    axes[0].set_ylim(1.85, 3.06)
    lm.save(fig, __file__, "ch04_mup")
