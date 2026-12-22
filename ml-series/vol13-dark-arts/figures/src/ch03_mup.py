"""Ch 3: why the best learning rate drifts with width, and muP's fix.

The organism is too slow to sweep many widths on a shared CPU, so we use its
little cousin: a character MLP that reads the previous three characters of the
same corpus (summed position-specific embeddings, two ReLU hidden layers of
width n, a readout to 49 characters) and predicts the next one. Adam
(beta 0.9/0.95, no weight decay), 500 steps of batch 128, 20-step warmup then
cosine decay. For each width we sweep the learning rate on a grid of powers of
two, for the standard parametrisation (SP) and for muP with base width 32
(Vol. 8, Chapter 4's table). Results cached in figures/data/ch03_mup.json.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
WIDTHS = [32, 64, 128, 256, 512]
LOG2_LRS = list(range(-13, -3))
N0, CTX, STEPS, BATCH = 32, 3, 500, 128


def experiment():
    import jax
    import jax.numpy as jnp
    import organism as org
    train, val = org.corpus()
    V = org.VOCAB

    def windows(ids, idx):
        x = np.stack([ids[idx + j] for j in range(CTX)], 1).astype(np.int32)
        return x, ids[idx + CTX].astype(np.int32)

    rng = np.random.default_rng(0)
    vx, vy = windows(val, rng.integers(0, len(val) - CTX - 1, size=8192))

    def init(n, key, mup):
        k = jax.random.split(key, 4)
        r = N0 / n if mup else 1.0
        return {"E": jax.random.normal(k[0], (CTX, V, n)) / np.sqrt(CTX),
                "W1": jax.random.normal(k[1], (n, n)) * np.sqrt(2 / n),
                "W2": jax.random.normal(k[2], (n, n)) * np.sqrt(2 / n),
                "W3": jax.random.normal(k[3], (n, V)) * np.sqrt(r / n)}

    def loss(p, x, y):
        h = sum(p["E"][j][x[:, j]] for j in range(CTX))
        h = jax.nn.relu(h @ p["W1"])
        h = jax.nn.relu(h @ p["W2"])
        lg = h @ p["W3"]
        return (jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, y[:, None], -1)[:, 0]).mean()

    def lr_at(s):
        w = 20
        return (s + 1) / w if s < w else 0.5 * (1 + np.cos(np.pi * (s - w) / (STEPS - w)))

    out = {}
    for mup in (False, True):
        for n in WIDTHS:
            mult = {"E": 1.0, "W1": N0 / n if mup else 1.0, "W2": N0 / n if mup else 1.0,
                    "W3": N0 / n if mup else 1.0}

            def step(p, m, v, t, x, y, lr):
                l, g = jax.value_and_grad(loss)(p, x, y)
                m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
                v = jax.tree_util.tree_map(lambda a, b: 0.95 * a + 0.05 * b * b, v, g)
                p = {k: p[k] - lr * mult[k] * (m[k] / (1 - 0.9 ** t)) / (jnp.sqrt(v[k] / (1 - 0.95 ** t)) + 1e-8)
                     for k in p}
                return p, m, v, l

            lrs = jnp.asarray([2.0 ** e for e in LOG2_LRS])
            P = jax.vmap(lambda _: init(n, jax.random.PRNGKey(n), mup))(lrs)
            M = jax.tree_util.tree_map(jnp.zeros_like, P)
            Vv = jax.tree_util.tree_map(jnp.zeros_like, P)
            vstep = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None, None, None, 0)))
            drng = np.random.default_rng(1)
            for s in range(STEPS):
                x, y = windows(train, drng.integers(0, len(train) - CTX - 1, size=BATCH))
                P, M, Vv, l = vstep(P, M, Vv, s + 1, x, y, lrs * lr_at(s))
            vl = jax.jit(jax.vmap(loss, in_axes=(0, None, None)))(P, vx, vy)
            vl = [float(a) if np.isfinite(a) else float("nan") for a in np.asarray(vl)]
            out[f"{'mup' if mup else 'sp'}_{n}"] = vl
            print(("muP" if mup else "SP "), n, " ".join(f"{a:.3f}" for a in vl), flush=True)
    return {"widths": WIDTHS, "log2_lrs": LOG2_LRS, "val": out}


if __name__ == "__main__":
    import organism as org
    R = org.cached("ch03_mup", experiment)
    fig, axs = lm.figure("wide", aspect=0.36, ncols=2, sharey=True)
    cols = [lm.cmap()(0.38 + 0.62 * i / (len(WIDTHS) - 1)) for i in range(len(WIDTHS))]
    x = np.array(R["log2_lrs"], float)
    best = {}
    for ax, kind, title in ((axs[0], "sp", "(a) standard parametrisation"), (axs[1], "mup", r"(b) $\mu$P, base width 32")):
        for n, c in zip(R["widths"], cols):
            y = np.array(R["val"][f"{kind}_{n}"], float)
            y = np.where(y > 3.0, np.nan, y)
            ax.plot(x, y, color=c, lw=1.5, marker="o", ms=2.5)
            i = int(np.nanargmin(y))
            best[(kind, n)] = x[i]
            ax.plot(x[i], y[i], marker="o", ms=6, mfc="white", mec=c, mew=1.6, zorder=5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"learning rate $\eta$ (log$_2$)")
        ax.set_xticks(x[::2]); ax.set_xticklabels([f"$2^{{{int(v)}}}$" for v in x[::2]])
        ax.set_ylim(1.86, 2.8)
    axs[0].set_ylabel("validation loss (nats/char)")
    for n, c, yy in zip(R["widths"], cols, np.linspace(2.74, 2.46, len(WIDTHS))):
        axs[1].text(-7.3, yy, f"width {n}", color=c, fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    print({k: v for k, v in best.items()})
    lm.save(fig, __file__, "ch03_mup")
