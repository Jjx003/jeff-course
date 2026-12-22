"""Ch 4: linear interpolation and mode connectivity on the organism.

Experiment (cached in figures/data/ch04_basins.json):
  * a constant-LR base run (peak 3e-3, 10-step warmup, AdamW defaults), with an
    EMA of the weights and checkpoints at the fork points;
  * forks at k in {0, 10, 50, 150}: a second branch with a different data
    order trains 200 steps from the base's state at k, and is paired with the
    base at step k + 200 (same number of steps since the fork);
  * an independent run (different init seed and data order), 200 steps;
  * loss along the straight line between each pair, the 50/50 ensemble,
    and the init -> final line (monotonic linear interpolation).
Repeated for three base seeds.
Figures: ch04_mli.pdf, ch04_forks.pdf.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import *  # noqa: F401,F403
import lmstyle as lm

FORKS = [0, 10, 50, 150]
Y = 200
ALPHAS = [round(a, 3) for a in np.linspace(-0.25, 1.25, 13)]


def one_seed(seed):
    cfg = org.Config(seed=seed)
    R = Runner(cfg)
    ev, ev_ens = make_eval(cfg)
    lr = const_lr(3e-3)
    p0 = org.init_params(cfg, jax.random.PRNGKey(seed))
    o0 = org.init_opt(p0)
    ck = set(FORKS) | {k + Y for k in FORKS}
    t = time.time()
    _, _, _, base, _ = R.run(p0, o0, 0, max(FORKS) + Y, lr, data_seed=10 * seed + 1, ckpts=ck)
    print("base", time.time() - t, flush=True)
    out = {"seed": seed, "forks": {}}
    # init -> final line (final = base at step Y)
    pT = base[Y][0]
    out["mli"] = {"alpha": ALPHAS, "loss": [ev(lerp(p0, pT, a)) for a in ALPHAS]}
    for k in FORKS:
        pk, ok = base[k]
        pb, _, _, _, _ = R.run(pk, ok, k, Y, lr, data_seed=10 * seed + 2)
        pa = base[k + Y][0]
        curve = [ev(lerp(pa, pb, a)) for a in np.linspace(0, 1, 9)]
        out["forks"][str(k)] = {"line": curve, "ens": ev_ens(pa, pb),
                                "dist": float(math.sqrt(sum(float(jnp.sum((a - b) ** 2)) for a, b in zip(leaves(pa), leaves(pb)))))}
        print("fork", k, curve[0], curve[4], curve[-1], time.time() - t, flush=True)
    # fully independent run: other init, other data order
    cfg2 = cfg.replace(seed=seed + 100)
    q0 = org.init_params(cfg2, jax.random.PRNGKey(seed + 100))
    pc, _, _, _, _ = R.run(q0, org.init_opt(q0), 0, Y, lr, data_seed=10 * seed + 3)
    curve = [ev(lerp(pT, pc, a)) for a in np.linspace(0, 1, 9)]
    out["indep"] = {"line": curve, "ens": ev_ens(pT, pc)}
    print("indep", curve[0], curve[4], curve[-1], time.time() - t, flush=True)
    return out


def experiment():
    return [one_seed(s) for s in (0, 1, 2)]


if __name__ == "__main__":
    data = org.cached("ch04_basins", experiment)
    lm.setup(accent="9A6B12")
    A = np.array(data[0]["mli"]["alpha"])
    # ---------------- Figure: monotonic linear interpolation -------------
    fig, ax = lm.figure("text", aspect=0.5)
    cols = [lm.ACCENT, lm.BLUE, lm.PURPLE]
    for d, c in zip(data, cols):
        ax.plot(A, d["mli"]["loss"], "-o", color=c, ms=3, lw=1.4, alpha=0.9)
    ax.axhline(math.log(org.VOCAB), color=lm.GRAY, lw=0.8, ls=":")
    ax.text(0.62, math.log(org.VOCAB) + 0.03, r"uniform guess, $\ln 49$", ha="center", va="bottom", fontsize=7.5, color=lm.GRAY)
    ax.axvline(0, color=lm.GRAY, lw=0.6); ax.axvline(1, color=lm.GRAY, lw=0.6)
    ax.set_xlabel(r"position on the line $\alpha$   ($\boldsymbol{\theta}_\alpha=(1-\alpha)\boldsymbol{\theta}_0+\alpha\boldsymbol{\theta}_T$)")
    ax.set_ylabel("validation loss (nats/char)")
    ax.set_ylim(2.25, 4.08)
    ax.text(0.02, 2.3, "init", fontsize=8, va="bottom")
    ax.text(0.98, 2.3, "trained", fontsize=8, va="bottom", ha="right")
    lm.save(fig, __file__, "ch04_mli")

    # ---------------- Figure: forks -------------------------------------
    fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.38})
    al = np.linspace(0, 1, 9)
    pal = {0: lm.CORAL, 10: lm.GOLD, 50: lm.GREEN, 150: lm.BLUE}
    d = data[0]
    a1.plot(al, d["indep"]["line"], color=lm.GRAY, lw=1.6, ls="--")
    for k in FORKS:
        a1.plot(al, d["forks"][str(k)]["line"], color=pal[k], lw=1.6)
    a1.set_xlabel(r"$\alpha$ along the line between the two runs")
    a1.set_ylabel("validation loss")
    a1.set_title("(a) loss along the straight line", loc="left")
    # direct labels at the midpoint
    for k in FORKS:
        yv = d["forks"][str(k)]["line"][4]
        xs_, dy, va = {0: (0.4, 0.008, "bottom"), 10: (0.8, -0.006, "top"), 50: (0.3, -0.006, "top")}.get(k, (0.5, 0.008, "bottom"))
        yv = np.interp(xs_, al, d["forks"][str(k)]["line"])
        a1.text(xs_, yv + dy, f"fork at $k={k}$", fontsize=7.5, color=pal[k], va=va, ha="center")
    yv = d["indep"]["line"][4]
    a1.text(0.56, yv, "different init", fontsize=7.5, color=lm.GRAY, va="bottom", ha="left")
    # (b) barrier vs fork point, 3 seeds
    xs = FORKS
    for d in data:
        bars = [d["forks"][str(k)]["line"][4] - 0.5 * (d["forks"][str(k)]["line"][0] + d["forks"][str(k)]["line"][-1]) for k in xs]
        ens = [d["forks"][str(k)]["ens"] - 0.5 * (d["forks"][str(k)]["line"][0] + d["forks"][str(k)]["line"][-1]) for k in xs]
        xp = [max(k, 3) for k in xs]
        a2.plot(xp, bars, "-o", color=lm.ACCENT, ms=3.5, lw=1.3, alpha=0.85)
        a2.plot(xp, ens, "-s", color=lm.TEAL, ms=3, lw=1.1, alpha=0.85)
    a2.text(12, 0.006, "weight average", color=lm.ACCENT, fontsize=7.5)
    a2.text(4, -0.036, "prediction ensemble", color=lm.TEAL, fontsize=7.5)
    a2.set_xscale("log")
    a2.set_xticks([3, 10, 50, 150]); a2.set_xticklabels(["0", "10", "50", "150"])
    a2.axhline(0, color=lm.GRAY, lw=0.7)
    a2.set_xlabel("fork point $k$ (steps of shared training)")
    a2.set_ylabel("loss $-$ mean of endpoints")
    a2.set_title("(b) barrier vs. fork point (3 seeds)", loc="left")
    lm.save(fig, __file__, "ch04_forks")
