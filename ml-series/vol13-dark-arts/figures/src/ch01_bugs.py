"""Ch 1: three silent bugs and the overfit-one-batch check.

Experiment (cached in figures/data/ch01_bugs.json), default config, seed 0:
  twoahead : targets are the character two ahead instead of the next one
  tiny     : an indexing slip leaves only the first 20,000 training characters
  onebatch : the deliberate sanity check: train on one fixed batch
  leak     : the causal mask is missing, so each position can see the future
The healthy reference run is seed 0 of ch01_seeds.
"""
import numpy as np
import ch01_common as C

org = C.org


def experiment():
    cfg = org.Config()
    train, _ = org.corpus()
    T, B = cfg.seq_len, cfg.batch_size

    def two_ahead(rng):
        while True:
            ix = rng.integers(0, len(train) - T - 2, size=B)
            x = np.stack([train[i:i + T] for i in ix]).astype(np.int32)
            y = np.stack([train[i + 2:i + T + 2] for i in ix]).astype(np.int32)
            yield x, y

    def one_batch(rng):
        x, y = next(org.batches(cfg, "train", rng))
        while True:
            yield x, y

    its = [two_ahead(np.random.default_rng(1000)),
           org.batches(cfg.replace(train_tokens=20000), "train", np.random.default_rng(1000)),
           one_batch(np.random.default_rng(1000))]
    logs = C.train_many(cfg, [0, 0, 0], iters=its)
    # train_many scores every run on the organism's standard (next-character)
    # validation batches, so the two-ahead run's val_loss is its loss on the
    # true task; the chapter quotes its training loss instead.
    out = {}
    for name, lg in zip(["twoahead", "tiny", "onebatch"], logs):
        lg["train_loss"] = [round(v, 5) for v in lg["train_loss"]]
        lg["grad_norm"] = [round(v, 5) for v in lg["grad_norm"]]
        del lg["update_rms"], lg["lr"]
        out[name] = lg

    # the leak: attention without the causal mask
    import jax
    import jax.numpy as jnp
    import math
    orig = org._attn

    def attn_nomask(cfg_, bp, x, stats):
        Bn, Tn, d = x.shape
        h = cfg_.n_head
        q, k, v = jnp.split(x @ bp["qkv"], 3, axis=-1)
        q, k, v = (t.reshape(Bn, Tn, h, d // h).transpose(0, 2, 1, 3) for t in (q, k, v))
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // h)
        stats.append(jnp.abs(att).max())
        att = jax.nn.softmax(att, axis=-1)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(Bn, Tn, d)
        return y @ bp["proj"]

    org._attn = attn_nomask
    try:
        lg, P = C.train_many(cfg, [0], keep_params=True, snap_steps=[])[:2]
        lg = lg[0]
        # per-position validation loss of the leaky model
        rng = np.random.default_rng(12345)
        it = org.batches(cfg, "val", rng, B=64)
        p0 = C._unstack(P, 0)
        f = jax.jit(lambda p, x, y: (jax.nn.logsumexp(org.forward(cfg, p, x), -1)
                    - jnp.take_along_axis(org.forward(cfg, p, x), y[..., None], -1)[..., 0]).mean(0))
        pos = np.mean([np.asarray(f(p0, *next(it))) for _ in range(8)], axis=0)
        lg["val_by_position"] = pos.tolist()
    finally:
        org._attn = orig
    lg["train_loss"] = [round(v, 5) for v in lg["train_loss"]]
    lg["grad_norm"] = [round(v, 5) for v in lg["grad_norm"]]
    del lg["update_rms"], lg["lr"]
    out["leak"] = lg
    return out


DATA = org.cached("ch01_bugs", experiment)

if __name__ == "__main__":
    for k, v in DATA.items():
        print(k, v["final_val"], v["train_loss"][-1])
    print(DATA["leak"]["val_by_position"][-3:])


def plot():
    import numpy as np
    import lmstyle as lm
    import ch01_seeds as S
    lm.setup(accent=C.ACCENT)
    ref = S.DATA["runs"][0]

    def smooth(v, k=25):
        v = np.asarray(v, float)
        return np.arange(len(v) - k + 1) + k // 2, np.convolve(v, np.ones(k) / k, mode="valid")

    fig, axs = lm.figure("wide", aspect=0.5, nrows=2, ncols=3,
                         gridspec_kw=dict(wspace=0.38, hspace=0.78))
    (a, b, c), (d, e, f) = axs

    def healthy(ax, val=True):
        x, y = smooth(ref["train_loss"])
        ax.plot(x, y, color=lm.GRAY, lw=1.0, alpha=0.7)
        if val:
            ax.plot(ref["eval_step"], ref["val_loss"], color=lm.GRAY, lw=1.0, ls="--", alpha=0.7)

    # (a) leak
    L = DATA["leak"]
    healthy(a)
    x, y = smooth(L["train_loss"]); a.plot(x, y, color=lm.CORAL, lw=1.5)
    a.plot(L["eval_step"], L["val_loss"], color=lm.CORAL, lw=1.3, ls="--")
    a.set_yscale("log"); a.set_ylim(0.03, 4.5)
    a.set_title("(a) leak: no causal mask", loc="left")
    a.text(590, 2.6, "healthy", color="#777777", fontsize=7.5, ha="right")
    # (b) leak by position
    pos = np.array(L["val_by_position"])
    b.bar(np.arange(64), pos, color=lm.CORAL, width=0.8)
    b.set_yscale("log"); b.set_ylim(3e-4, 8)
    b.set_xlabel("position in the 64-character window")
    b.set_title("(b) leak: loss by position", loc="left")
    lm.annotate(b, f"last position: {pos[-1]:.2f}\n(no future\nto peek at)", xy=(62.5, 1.5),
                xytext=(2, 0.08), color=lm.CORAL)
    b.text(30, pos[:-1].mean() * 5, f"the other 63: about {pos[:-1].mean():.4f}", ha="center",
           fontsize=7.5, color=lm.CORAL)
    # (c) two ahead
    T = DATA["twoahead"]
    healthy(c, val=False)
    x, y = smooth(T["train_loss"]); c.plot(x, y, color=lm.PURPLE, lw=1.5)
    c.set_ylim(1.9, 3.4)
    c.set_title("(c) targets two ahead", loc="left")
    c.text(590, 2.95, "buggy", color=lm.PURPLE, fontsize=7.5, ha="right")
    c.text(590, 2.03, "healthy", color="#777777", fontsize=7.5, ha="right")
    # (d) tiny data
    Ti = DATA["tiny"]
    healthy(d)
    x, y = smooth(Ti["train_loss"]); d.plot(x, y, color=lm.GREEN, lw=1.5)
    d.plot(Ti["eval_step"], Ti["val_loss"], color=lm.GREEN, lw=1.3, ls="--")
    d.set_title("(d) only 20,000 characters", loc="left")
    d.text(590, 2.47, "validation", color=lm.GREEN, fontsize=7.5, ha="right", va="bottom")
    d.text(590, 1.63, "training", color=lm.GREEN, fontsize=7.5, ha="right", va="bottom")
    d.set_ylim(1.6, 3.3)
    d.set_xlabel("training step")
    # (e) one batch
    O = DATA["onebatch"]
    healthy(e)
    e.plot(np.arange(len(O["train_loss"])), O["train_loss"], color=lm.ACCENT, lw=1.5)
    e.plot(O["eval_step"], O["val_loss"], color=lm.ACCENT, lw=1.3, ls="--")
    e.set_yscale("log")
    e.text(590, 14, "validation", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")
    e.text(590, 0.022, "training", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")
    e.set_ylim(5e-3, 60)
    e.set_title("(e) sanity check: one batch", loc="left")
    e.set_xlabel("training step")
    # (f) gradient norms
    for lg, col, name in [(ref, lm.GRAY, "healthy"), (L, lm.CORAL, "leak"), (O, lm.ACCENT, "one batch"),
                          (Ti, lm.GREEN, "20k chars")]:
        x, y = smooth(lg["grad_norm"], 9)
        f.plot(x, y, color=col, lw=1.3, label=name, alpha=0.95)
    f.set_yscale("log"); f.set_ylim(1e-8, 30)
    f.set_title("(f) gradient norm", loc="left")
    f.set_xlabel("training step")
    f.legend(fontsize=7, loc="lower left", ncol=2, handlelength=1.0, columnspacing=0.8,
             borderaxespad=0.2, labelspacing=0.25)
    for ax in (a, c, d, e):
        ax.set_ylabel("loss")
        ax.set_xlim(0, 600)
    a.set_xlim(0, 600); f.set_xlim(0, 600)
    lm.save(fig, __file__, "ch01_bugs")


if __name__ == "__main__":
    plot()
