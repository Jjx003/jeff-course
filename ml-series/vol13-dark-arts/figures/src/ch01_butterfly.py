"""Ch 1: the butterfly effect in training.

Experiment (cached in figures/data/ch01_butterfly.json): five default runs
trained side by side.
  0 base      : seed 0 (init 0, data 0)
  1 copy      : an exact copy of run 0 (the control: must stay identical)
  2 ulp       : run 0 with ONE weight nudged by one float32 ulp at init
  3 token     : run 0 with ONE character changed in the very first batch
  4 newseed   : a completely different seed (init 1, data 1)
At log-spaced steps we record each run's distance from run 0 in weight
space and its validation loss.
"""
import numpy as np
import ch01_common as C

org = C.org
SNAPS = [1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 120, 200, 300, 450, 600]


def experiment():
    import jax
    import jax.numpy as jnp
    cfg = org.Config()

    def perturb(k, p):
        if k != 2:
            return p
        w = np.asarray(p["blocks"][0]["qkv"]).copy()
        w[5, 7] = np.nextafter(w[5, 7], np.float32(np.inf), dtype=np.float32)
        p = jax.tree_util.tree_map(lambda x: x, p)
        p["blocks"][0]["qkv"] = jnp.asarray(w)
        return p

    def batch_fn(k, x, y, step):
        if k == 3 and step == 0:
            x, y = x.copy(), y.copy()
            new = (y[0, 10] + 1) % org.VOCAB      # a different character
            y[0, 10] = new
            x[0, 11] = new                         # the same position of the text
        return x, y

    logs, P, snaps = C.train_many(cfg, [0, 0, 0, 0, 1], [0, 0, 0, 0, 1], perturb=perturb,
                                  batch_fn=batch_fn, keep_params=True, snap_steps=SNAPS)
    rng = np.random.default_rng(12345)
    it = org.batches(cfg, "val", rng, B=64)
    ev = [next(it) for _ in range(cfg.eval_batches)]
    f = jax.jit(jax.vmap(lambda p, x, y: org.loss_fn(cfg, p, x, y)[1], in_axes=(0, None, None)))
    out = dict(step=[], dist=[], rel=[], val=[])
    for step, Ps in snaps:
        flat = np.concatenate([np.asarray(l).reshape(5, -1) for l in jax.tree_util.tree_leaves(Ps)], axis=1).astype(np.float64)
        d = np.linalg.norm(flat - flat[0:1], axis=1)
        out["step"].append(step)
        out["dist"].append(d.tolist())
        out["rel"].append((d / np.linalg.norm(flat[0])).tolist())
        out["val"].append(np.mean([np.asarray(f(Ps, x, y)) for x, y in ev], axis=0).tolist())
    out["train_loss"] = [[round(v, 6) for v in lg["train_loss"]] for lg in logs]
    out["final_val"] = [lg["final_val"] for lg in logs]
    return out


DATA = org.cached("ch01_butterfly", experiment)


def experiment_hot():
    """The same one-ulp nudge at higher peak learning rates (1e-2 and 3e-2).
    Runs: 0 base lr 1e-2, 1 nudged lr 1e-2, 2 base lr 3e-2, 3 nudged lr 3e-2."""
    import jax
    import jax.numpy as jnp
    cfg = org.Config()

    def perturb(k, p):
        if k not in (1, 3):
            return p
        w = np.asarray(p["blocks"][0]["qkv"]).copy()
        w[5, 7] = np.nextafter(w[5, 7], np.float32(np.inf), dtype=np.float32)
        p = jax.tree_util.tree_map(lambda x: x, p)
        p["blocks"][0]["qkv"] = jnp.asarray(w)
        return p

    logs, P, snaps = C.train_many(cfg, [0, 0, 0, 0], lrs=[1e-2, 1e-2, 3e-2, 3e-2], perturb=perturb,
                                  keep_params=True, snap_steps=SNAPS)
    rng = np.random.default_rng(12345)
    it = org.batches(cfg, "val", rng, B=64)
    ev = [next(it) for _ in range(cfg.eval_batches)]
    f = jax.jit(jax.vmap(lambda p, x, y: org.loss_fn(cfg, p, x, y)[1], in_axes=(0, None, None)))
    out = dict(step=[], rel=[], val=[])
    for step, Ps in snaps:
        flat = np.concatenate([np.asarray(l).reshape(4, -1) for l in jax.tree_util.tree_leaves(Ps)], axis=1).astype(np.float64)
        rel = [float(np.linalg.norm(flat[1] - flat[0]) / np.linalg.norm(flat[0])),
               float(np.linalg.norm(flat[3] - flat[2]) / np.linalg.norm(flat[2]))]
        out["step"].append(step)
        out["rel"].append(rel)
        out["val"].append(np.mean([np.asarray(f(Ps, x, y)) for x, y in ev], axis=0).tolist())
    out["train_loss"] = [[round(v, 6) for v in lg["train_loss"]] for lg in logs]
    out["final_val"] = [lg["final_val"] for lg in logs]
    return out


HOT = org.cached("ch01_butterfly_hot", experiment_hot)



def plot():
    import numpy as np
    import lmstyle as lm
    import ch01_seeds as S
    lm.setup(accent=C.ACCENT)
    sd = S.stats()["both"][1]
    st = np.array(DATA["step"], float)
    st[st == 0] = 0.6                       # draw the initial state just left of step 1
    rel = np.array(DATA["rel"]); val = np.array(DATA["val"])
    hrel = np.array(HOT["rel"]); hval = np.array(HOT["val"])
    fig, (a, b) = lm.figure("wide", aspect=0.38, ncols=2, gridspec_kw=dict(wspace=0.3))
    series = [
        (rel[:, 2], np.abs(val[:, 2] - val[:, 0]), lm.BLUE, r"one ulp, lr $3\times10^{-3}$ (default)"),
        (hrel[:, 0], np.abs(hval[:, 1] - hval[:, 0]), lm.GREEN, r"one ulp, lr $10^{-2}$"),
        (hrel[:, 1], np.abs(hval[:, 3] - hval[:, 2]), lm.CORAL, r"one ulp, lr $3\times10^{-2}$"),
        (rel[:, 3], np.abs(val[:, 3] - val[:, 0]), lm.PURPLE, "one character, default lr"),
    ]
    for r, dv, c, name in series:
        ok = r > 0
        a.plot(st[ok], r[ok], color=c, lw=1.6, marker="o", ms=2.3, label=name)
        m = dv > 0
        b.plot(st[m], dv[m], color=c, lw=1.6, marker="o", ms=2.3)
    a.plot(st, rel[:, 4], color=lm.GRAY, lw=1.2, ls=(0, (4, 3)))
    a.text(1.0, rel[0, 4] * 1.6, "a different seed", color="#777777", fontsize=7.5)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_ylim(5e-12, 5)
    a.set_xticks([0.6, 1, 10, 100, 600]); a.set_xticklabels(["init", "1", "10", "100", "600"])
    a.set_xlabel("training step")
    a.set_ylabel("relative distance in weight space")
    a.set_title("(a) how far apart the weights drift", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.2), handlelength=1.5, columnspacing=1.2)
    b.set_xscale("log"); b.set_yscale("log")
    b.axhline(sd, color=lm.GRAY, lw=1.0, ls=(0, (4, 3)))
    b.text(1.0, sd * 1.25, r"$\sigma_{\mathrm{seed}}$ (six seeds)", color="#777777", fontsize=7.5)
    b.set_xticks([1, 10, 100, 600]); b.set_xticklabels(["1", "10", "100", "600"])
    b.set_xlim(0.8, 800)
    b.set_xlabel("training step")
    b.set_ylabel("|difference in validation loss|")
    b.set_title("(b) how different the losses are", loc="left")
    lm.save(fig, __file__, "ch01_butterfly")


if __name__ == "__main__":
    plot()
