"""Ch 4: the river valley in the organism.

Experiment (cached in figures/data/ch04_river.json): a constant-LR run
(peak 3e-3 after a 10-step warmup, AdamW defaults) with an evaluation-only EMA
of the weights (decay 0.99, a window of about 100 steps). From the run's state
at steps 200 and 400 we branch a 100-step linear cooldown to zero. Seed 0 runs
600 steps with both cooldowns; seeds 1 and 2 run 400 steps with the cooldown
from step 300, to check the EMA-vs-cooldown comparison across seeds.
Figure: ch04_river_organism.pdf.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import *  # noqa: F401,F403
import lmstyle as lm

PEAK = 3e-3


def one(seed, total, branch_at):
    cfg = org.Config(seed=seed)
    R = Runner(cfg)
    ev, _ = make_eval(cfg)
    lr = const_lr(PEAK)
    p0 = org.init_params(cfg, jax.random.PRNGKey(seed))
    _, _, _, ck, curve = R.run(p0, org.init_opt(p0), 0, total, lr, data_seed=seed + 1,
                               ema=p0, ckpts=set(branch_at), every=25, ev=ev)
    cools = {}
    for b in branch_at:
        p, o = ck[b]
        dec = lambda s, b=b: PEAK * max(0.0, 1 - (s - b + 1) / 100)
        _, _, _, _, c = R.run(p, o, b, 100, dec, data_seed=seed + 50, every=25, ev=ev)
        cools[str(b)] = c
        print(seed, b, c[-1], flush=True)
    return {"curve": curve, "cool": cools}


def experiment():
    return {"0": one(0, 600, [200, 400]), "1": one(1, 400, [300]), "2": one(2, 400, [300])}


if __name__ == "__main__":
    data = org.cached("ch04_river", experiment)
    lm.setup(accent="9A6B12")
    import numpy as np
    fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2,
                              gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.42})
    # (a) seed 0: how far below the constant-LR run each alternative sits
    d = data["0"]
    raw = {r["step"]: r["raw"] for r in d["curve"]}
    st = [r["step"] for r in d["curve"]]
    a1.axhline(0, color=lm.ACCENT, lw=1.6)
    a1.plot(st, [r["ema"] - r["raw"] for r in d["curve"]], color=lm.TEAL, lw=1.4, ls="--")
    for b, c in d["cool"].items():
        b = int(b)
        a1.plot([b] + [r["step"] for r in c], [0] + [r["raw"] - raw[r["step"]] for r in c],
                color=lm.CORAL, lw=1.6, marker="o", ms=2.5)
    a1.text(605, 0.004, "constant LR", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")
    a1.text(295, -0.054, "EMA of the same weights", color=lm.TEAL, fontsize=7.5, ha="center", va="top")
    a1.text(232, -0.032, "cooldown\nfrom 200", color=lm.CORAL, fontsize=7.5, ha="right", va="top")
    a1.text(512, -0.058, "cooldown\nfrom 400", color=lm.CORAL, fontsize=7.5, ha="left", va="center")
    a1.set_xlim(50, 610); a1.set_ylim(-0.07, 0.02)
    a1.set_xlabel("step"); a1.set_ylabel("loss minus constant-LR loss")
    a1.set_title("(a) seed 0, relative to the constant run", loc="left")
    # (b) gains at the end of each cooldown
    rows = []
    for sd, v in data.items():
        for b, c in v["cool"].items():
            e = int(b) + 100
            ema = {r["step"]: r["ema"] for r in v["curve"]}[e]
            r0 = {r["step"]: r["raw"] for r in v["curve"]}[e]
            rows.append((f"seed {sd}\nfrom {b}", r0 - c[-1]["raw"], r0 - ema))
    x = np.arange(len(rows))
    a2.bar(x - 0.18, [r[1] for r in rows], 0.34, color=lm.CORAL, label="cooldown")
    a2.bar(x + 0.18, [r[2] for r in rows], 0.34, color=lm.TEAL, label="EMA")
    for xi, r in zip(x, rows):
        if r[1] > 0.01:
            a2.text(xi, max(r[1], r[2]) + 0.002, f"EMA {100 * r[2] / r[1]:.0f}%", ha="center", va="bottom",
                    fontsize=6.5, color=lm.TEAL)
    a2.set_xticks(x); a2.set_xticklabels([r[0] for r in rows], fontsize=7)
    a2.set_ylabel("gain over constant LR (nats)")
    a2.legend(frameon=False, fontsize=7.5, loc="upper right")
    a2.set_ylim(0, 0.085); a2.set_xlim(-0.6, len(rows) - 0.35)
    a2.set_title("(b) gain after 100 steps", loc="left")
    for r in rows: print(r)
    lm.save(fig, __file__, "ch04_river_organism")
