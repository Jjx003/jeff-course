"""Shared helpers for the Ch 4 toy experiments on a character-level MLP.

Not a figure script: running it does nothing. The task: predict the next
character of the organism's corpus from the previous C characters (one-hot),
with a small fully connected network. Cheap enough to train many copies.
"""
import pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import organism as org  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

V = org.VOCAB
tmap = jax.tree_util.tree_map


def windows(C, n, split="train", seed=0, limit=0):
    tr, va = org.corpus()
    ids = tr if split == "train" else va
    if limit:
        ids = ids[:limit]
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(ids) - C - 1, size=n)
    X = np.stack([ids[i:i + C] for i in ix]).astype(np.int32)
    return X, ids[ix + C].astype(np.int32)


def init_relu(key, C, w):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"W1": jax.random.normal(k1, (C * V, w)) / np.sqrt(C), "b1": jnp.zeros(w),
            "W2": jax.random.normal(k2, (w, w)) * np.sqrt(2 / w), "b2": jnp.zeros(w),
            "W3": jax.random.normal(k3, (w, V)) * np.sqrt(1 / w), "b3": jnp.zeros(V)}


def hidden(p, X):
    C = X.shape[1]
    h1 = jax.nn.relu(p["W1"][X + jnp.arange(C) * V].sum(1) + p["b1"])
    h2 = jax.nn.relu(h1 @ p["W2"] + p["b2"])
    return h1, h2


def logits(p, X):
    return hidden(p, X)[1] @ p["W3"] + p["b3"]


def xent(p, X, Y):
    lg = logits(p, X)
    return (jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, Y[:, None], -1)[:, 0]).mean()


def adam_train(p, sample, steps, lr, sam_rho=0.0, loss=xent):
    """Adam (b1=.9, b2=.999). sample(t) -> (X, Y). Optional SAM perturbation."""
    m = tmap(jnp.zeros_like, p); v = tmap(jnp.zeros_like, p)

    @jax.jit
    def step(p, m, v, X, Y, t):
        g = jax.grad(loss)(p, X, Y)
        if sam_rho:
            gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
            pe = tmap(lambda a, b: a + sam_rho * b / (gn + 1e-12), p, g)
            g = jax.grad(loss)(pe, X, Y)
        m = tmap(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = tmap(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
        p = tmap(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, m, v)
        return p, m, v
    for t in range(1, steps + 1):
        X, Y = sample(t)
        p, m, v = step(p, m, v, X, Y, t)
    return p


def lerp(a, b, t):
    return tmap(lambda x, y: (1 - t) * x + t * y, a, b)


if __name__ == "__main__":
    pass
