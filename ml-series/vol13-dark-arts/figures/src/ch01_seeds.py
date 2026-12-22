"""Ch 1: seed-to-seed variation of the model organism (and the default run).

Experiment (cached in figures/data/ch01_seeds.json): 16 default runs.
  both : init seed = data seed = s, s = 0..5
  init : init seed s = 1..5, data seed 0     (only the initialisation varies)
  data : init seed 0, data seed s = 1..5     (only the batch order varies)
Also stores, for the seed-0 run, text samples at a few checkpoints and the
per-batch validation losses of the six 'both' runs on 64 held-out batches
(for the paired-comparison figure).
"""
import numpy as np
import ch01_common as C

org = C.org


GROUPS = {"both": [(s, s) for s in range(6)],
          "init": [(s, 0) for s in range(1, 6)],
          "data": [(0, s) for s in range(1, 6)]}


def _slim(lg, g):
    lg["group"] = g
    lg["train_loss"] = [round(v, 5) for v in lg["train_loss"]]
    for k in ("grad_norm", "update_rms", "lr"):
        lg[k] = [round(v, 5) for v in lg[k]]
    return lg


def experiment_group(g):
    cfg = org.Config()
    pairs = GROUPS[g]
    if g != "both":
        logs = C.train_many(cfg, [p[0] for p in pairs], [p[1] for p in pairs])
        return dict(runs=[_slim(l, g) for l in logs])
    logs, P, snaps = C.train_many(cfg, [p[0] for p in pairs], [p[1] for p in pairs],
                                  keep_params=True, snap_steps=[50, 150, 600])
    samples = {}
    for step, Ps in snaps:
        samples[str(step)] = C.sample(cfg, C._unstack(Ps, 0), "the gradient ", n=150, seed=1)
    del snaps
    import jax
    rng = np.random.default_rng(777)
    it = org.batches(cfg, "val", rng, B=64)
    f = jax.jit(jax.vmap(lambda p, x, y: org.loss_fn(cfg, p, x, y)[1], in_axes=(0, None, None)))
    per_batch = []
    for _ in range(64):
        x, y = next(it)
        per_batch.append([float(v) for v in np.asarray(f(P, x, y))])
    return dict(runs=[_slim(l, g) for l in logs], samples=samples, per_batch=per_batch)


def _load():
    parts = {g: org.cached(f"ch01_seeds_{g}", lambda g=g: experiment_group(g)) for g in GROUPS}
    return dict(runs=parts["both"]["runs"] + parts["init"]["runs"] + parts["data"]["runs"],
                samples=parts["both"]["samples"], per_batch=parts["both"]["per_batch"])


DATA = _load()

if __name__ == "__main__":
    for r in DATA["runs"]:
        print(r["group"], r["config"], round(r["final_val"], 4), r["train_loss"][0])
    for k, v in DATA["samples"].items():
        print(k, repr(v))


def stats():
    import numpy as np
    out = {}
    for g in ("both", "init", "data"):
        v = [r["final_val"] for r in DATA["runs"] if r["group"] == g]
        if g != "both":   # the seed-0 run belongs to every group
            v = [DATA["runs"][0]["final_val"]] + v
        out[g] = (float(np.mean(v)), float(np.std(v, ddof=1)), v)
    return out


def plot():
    import numpy as np
    import lmstyle as lm
    lm.setup(accent=C.ACCENT)
    st = stats()
    fig, (a, b) = lm.figure("wide", aspect=0.36, ncols=2,
                            gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
    # (a) training curves of the six fully independent seeds, late phase
    both = [r for r in DATA["runs"] if r["group"] == "both"]
    k = 25
    for i, r in enumerate(both):
        tl = np.array(r["train_loss"])
        sm = np.convolve(tl, np.ones(k) / k, mode="valid")
        x = np.arange(len(sm)) + k // 2
        a.plot(np.arange(len(tl)), tl, color=lm.GRAY, lw=0.4, alpha=0.25)
        a.plot(x, sm, color=lm.ACCENT, lw=1.0, alpha=0.85)
        a.plot(r["eval_step"], r["val_loss"], color=lm.CORAL, lw=1.0, alpha=0.85)
    a.set_xlim(150, 600)
    a.set_ylim(1.95, 2.75)
    a.set_xlabel("training step")
    a.set_ylabel("loss (nats / char)")
    a.set_title("(a) six seeds", loc="left")
    a.text(590, 2.29, "validation", color=lm.CORAL, ha="right", fontsize=8)
    a.text(590, 2.02, "training (25-step average)", color=lm.ACCENT, ha="right", fontsize=8)
    a.text(160, 2.70, "raw per-step training loss", color="#888888", fontsize=7.5)
    # (b) final validation loss by source of randomness
    labels = {"both": "both seeds\nvary", "init": "init seed\nonly", "data": "data seed\nonly"}
    cols = {"both": lm.ACCENT, "init": lm.PURPLE, "data": lm.GREEN}
    for j, g in enumerate(("both", "init", "data")):
        m, s, v = st[g]
        xs = j + np.linspace(-0.12, 0.12, len(v))
        b.scatter(xs, v, s=16, color=cols[g], zorder=3, edgecolor="white", linewidth=0.5)
        b.errorbar(j + 0.3, m, yerr=s, color=cols[g], capsize=3, lw=1.2, marker="_", ms=10)
        b.text(j + 0.1, 2.128, f"sd {s:.3f}", ha="center", va="bottom", fontsize=7.5, color=cols[g])
    b.set_xticks(range(3))
    b.set_xticklabels([labels[g] for g in ("both", "init", "data")], fontsize=8)
    b.set_xlim(-0.5, 2.6)
    b.set_ylim(2.125, 2.225)
    b.set_ylabel("final validation loss")
    b.set_title("(b) what varies", loc="left")
    lm.save(fig, __file__, "ch01_seeds")


if __name__ == "__main__":
    plot()


def plot_stats():
    import numpy as np
    import lmstyle as lm
    lm.setup(accent=C.ACCENT)
    pb = np.array(DATA["per_batch"])            # (64 batches, 6 models)
    A, B = pb[:, 0], pb[:, 1]
    sd = stats()["both"][1]
    fig, (a, b) = lm.figure("wide", aspect=0.38, ncols=2, gridspec_kw=dict(wspace=0.32))
    # (a) paired per-batch losses
    lo, hi = pb.min() - 0.05, pb.max() + 0.05
    a.plot([lo, hi], [lo, hi], color=lm.GRAY, lw=0.8, ls=(0, (4, 3)))
    a.scatter(A, B, s=12, color=lm.ACCENT, edgecolor="white", linewidth=0.4, zorder=3)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_aspect("equal")
    a.set_xlabel("seed 0: loss on batch")
    a.set_ylabel("seed 1: loss on the same batch")
    a.set_title("(a) 64 validation batches", loc="left")
    a.text(0.04, 0.95, f"batch-to-batch sd {A.std(ddof=1):.3f}\nsd of the differences {np.std(A - B, ddof=1):.3f}",
           transform=a.transAxes, fontsize=7.5, va="top")
    a.text(0.96, 0.05, "every batch is easier\nfor seed 1 than seed 0", transform=a.transAxes,
           fontsize=7.5, ha="right", va="bottom", color="#555555")
    # (b) smallest difference a comparison can resolve, vs seeds per arm
    n = np.arange(1, 31)
    for mult, col, name in [(2.0 * np.sqrt(2), lm.ACCENT, "2 standard errors"),
                            ((1.96 + 0.84) * np.sqrt(2), lm.CORAL, "80% power")]:
        b.plot(n, mult * sd / np.sqrt(n), color=col, lw=1.8)
        b.text(n[-1] + 0.5, mult * sd / np.sqrt(n[-1]), name, color=col, fontsize=7.5, va="center")
    b.set_xlim(1, 42)
    b.set_ylim(0, None)
    b.set_xlabel("seeds per configuration, $n$")
    b.set_ylabel("smallest resolvable difference")
    b.set_title(r"(b) with $\sigma_{\mathrm{seed}}=%.3f$" % sd, loc="left")
    lm.save(fig, __file__, "ch01_stats")


if __name__ == "__main__":
    plot_stats()
