"""Ch 6: running parity -- a transformer's shortcut vs a GRU's algorithm.

Task: a random bit string b_1..b_T; at every position t predict the parity of
b_1..b_t (dense supervision). Train on length T_train = 16, test on lengths
up to 128 and record accuracy at each position. Models: a 2-layer causal
transformer (pre-norm, 4 heads, d=64, fixed sinusoidal positions so every
position has a well-defined encoding) and a 1-layer GRU (hidden 64).
Seeds 0-2. Cached in figures/data/ch06_parity.json.
"""
import os, sys, json, pathlib
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np

DATA = HERE.parents[1] / "data" / "ch06_parity.json"
T_TRAIN, T_TEST, D = 16, 128, 64


def batch(rng, B, T):
    b = rng.integers(0, 2, size=(B, T))
    return b.astype(np.int32), (np.cumsum(b, 1) % 2).astype(np.int32)


def run_one(model, seed, steps=1500, lr=1e-3, B=64):
    import jax, jax.numpy as jnp, optax

    def ln(x, eps=1e-5):
        mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / jnp.sqrt(var + eps)

    pos = np.arange(T_TEST)[:, None] / (10000 ** (np.arange(0, D, 2) / D))[None]
    PE = jnp.array(np.concatenate([np.sin(pos), np.cos(pos)], 1))
    key = jax.random.PRNGKey(seed); ks = iter(jax.random.split(key, 32))
    n = lambda s, std: std * jax.random.normal(next(ks), s)
    if model == "transformer":
        p = dict(emb=n((2, D), 1.0), out=n((D, 2), D ** -0.5),
                 blocks=[dict(qkv=n((D, 3 * D), D ** -0.5), o=n((D, D), D ** -0.5),
                              fc=n((D, 4 * D), D ** -0.5), fo=n((4 * D, D), (4 * D) ** -0.5)) for _ in range(2)])
    else:
        p = dict(emb=n((2, D), 1.0), out=n((D, 2), D ** -0.5),
                 wz=n((2 * D, D), (2 * D) ** -0.5), wr=n((2 * D, D), (2 * D) ** -0.5),
                 wh=n((2 * D, D), (2 * D) ** -0.5), bz=jnp.zeros(D), br=jnp.zeros(D), bh=jnp.zeros(D))

    def forward(p, b):
        Bn, T = b.shape
        x = p["emb"][b]
        if model == "transformer":
            x = x + PE[:T]
            mask = jnp.tril(jnp.ones((T, T), bool))
            for bp in p["blocks"]:
                q, k, v = jnp.split(ln(x) @ bp["qkv"], 3, -1)
                q, k, v = (t.reshape(Bn, T, 4, D // 4).transpose(0, 2, 1, 3) for t in (q, k, v))
                a = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(D // 4), -1e9)
                y = (jax.nn.softmax(a, -1) @ v).transpose(0, 2, 1, 3).reshape(Bn, T, D)
                x = x + y @ bp["o"]
                x = x + jax.nn.gelu(ln(x) @ bp["fc"]) @ bp["fo"]
            return ln(x) @ p["out"]

        def cell(h, xt):            # standard GRU cell
            hx = jnp.concatenate([h, xt], -1)
            z = jax.nn.sigmoid(hx @ p["wz"] + p["bz"]); r = jax.nn.sigmoid(hx @ p["wr"] + p["br"])
            ht = jnp.tanh(jnp.concatenate([r * h, xt], -1) @ p["wh"] + p["bh"])
            h = (1 - z) * h + z * ht
            return h, h
        _, hs = jax.lax.scan(cell, jnp.zeros((Bn, D)), x.transpose(1, 0, 2))
        return hs.transpose(1, 0, 2) @ p["out"]

    def loss(p, b, y):
        lp = jax.nn.log_softmax(forward(p, b), -1)
        return -jnp.take_along_axis(lp, y[..., None], -1).mean()

    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(optax.warmup_cosine_decay_schedule(0.0, lr, 100, steps, lr * 0.05), weight_decay=0.01))
    st = opt.init(p)

    @jax.jit
    def upd(p, st, b, y):
        l, g = jax.value_and_grad(loss)(p, b, y)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    rng = np.random.default_rng(seed)
    for s in range(steps):
        p, st, l = upd(p, st, *batch(rng, B, T_TRAIN))
    b, y = batch(np.random.default_rng(777), 512, T_TEST)
    pred = jax.jit(forward)(p, b).argmax(-1)
    acc = (np.array(pred) == y).mean(0)
    return dict(model=model, seed=seed, acc_by_pos=acc.tolist(), final_train_loss=float(l))


def plot():
    import lmstyle as lm
    lm.setup(accent="9A6B12")
    res = json.loads(DATA.read_text())
    fig, ax = lm.figure("text", aspect=0.55)
    t = np.arange(1, T_TEST + 1)
    ax.axvspan(0.5, T_TRAIN + 0.5, color=lm.GOLD, alpha=0.12, lw=0)
    lm.annotate(ax, "training lengths ($\\leq 16$)", (12, 0.8), (26, 0.76), color="#7a5a00")
    for m, c, lab in [("gru", lm.GREEN, "GRU"), ("transformer", lm.ACCENT, "transformer")]:
        A = np.array([r["acc_by_pos"] for r in res if r["model"] == m])
        for row in A:
            ax.plot(t, row, color=c, lw=0.7, alpha=0.35)
        ax.plot(t, A.mean(0), color=c, lw=1.8)
        ax.text(T_TEST + 2, A.mean(0)[-8:].mean(), lab, color=c, fontsize=8, va="center")
    ax.axhline(0.5, color=lm.GRAY, lw=0.8, ls=":")
    ax.text(70, 0.46, "chance", color=lm.GRAY, fontsize=7.5, va="top")
    ax.set_xlim(0.5, T_TEST + 0.5); ax.set_ylim(0.3, 1.03)
    ax.set_xlabel("position $t$ in the test string")
    ax.set_ylabel("accuracy of running parity at $t$")
    lm.save(fig, __file__, "ch06_parity")


if __name__ == "__main__":
    if not DATA.exists():
        DATA.write_text(json.dumps([run_one(m, s) for m in ("transformer", "gru") for s in range(3)]))
    plot()
