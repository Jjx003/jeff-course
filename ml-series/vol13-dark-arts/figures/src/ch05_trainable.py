"""Figure: which deep tanh networks can be trained? Heatmap of training accuracy
over (weight variance, depth) against the mean-field depth scale.

Synthetic task: 10 Gaussian clusters in 64 dimensions (not a real dataset)."""
import json
import os
import pathlib
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import numpy as np  # noqa: E402
import ch05_meanfield as mf  # noqa: E402

DATA = HERE.parent / "data" / "ch05_trainable.json"
SB2 = 0.05
SW2 = [0.6, 1.0, 1.4, 1.76, 2.2, 2.8, 3.5, 4.4]
DEPTHS = [8, 16, 32, 48, 64, 96]


def experiment():
    import jax
    import jax.numpy as jnp
    D, K, N, LR, STEPS = 64, 10, 4096, 1e-2, 500
    rng = np.random.default_rng(0)
    C = rng.normal(size=(K, D))
    y = rng.integers(0, K, N)
    X = C[y] + 1.5 * rng.normal(size=(N, D))
    X = X / np.linalg.norm(X, axis=1, keepdims=True) * np.sqrt(D)
    X = jnp.asarray(X, jnp.float32)
    Y = jnp.asarray(y)

    def init(key, L, sw2):
        k1, k2, k3 = jax.random.split(key, 3)
        return dict(Ws=jax.random.normal(k1, (L, D, D)) * jnp.sqrt(sw2 / D),
                    bs=jax.random.normal(k2, (L, D)) * jnp.sqrt(SB2),
                    Wo=jax.random.normal(k3, (D, K)) * jnp.sqrt(1.0 / D))

    def fwd(p, x):
        h = x @ p["Ws"][0] + p["bs"][0]
        h, _ = jax.lax.scan(lambda h, wb: (jnp.tanh(h) @ wb[0] + wb[1], None), h, (p["Ws"][1:], p["bs"][1:]))
        return jnp.tanh(h) @ p["Wo"]

    def loss(p, x, y):
        lo = fwd(p, x)
        return (jax.nn.logsumexp(lo, -1) - jnp.take_along_axis(lo, y[:, None], -1)[:, 0]).mean()

    def train(p, key):
        def step(p, k):
            ix = jax.random.randint(k, (128,), 0, N)
            g = jax.grad(loss)(p, X[ix], Y[ix])
            return jax.tree_util.tree_map(lambda a, b: a - LR * b, p, g), None
        p, _ = jax.lax.scan(step, p, jax.random.split(key, STEPS))
        return (fwd(p, X).argmax(-1) == Y).mean()

    trainv = jax.jit(jax.vmap(train, in_axes=(0, None)))
    acc = {}
    for L in DEPTHS:
        ps = jax.vmap(lambda s: init(jax.random.PRNGKey(1), L, s))(jnp.array(SW2))
        acc[str(L)] = [float(a) for a in trainv(ps, jax.random.PRNGKey(2))]
        print(L, np.round(acc[str(L)], 2), flush=True)
    return {"sw2": SW2, "depths": DEPTHS, "sb2": SB2, "acc": acc}


def get():
    if DATA.exists():
        return json.loads(DATA.read_text())
    out = experiment()
    DATA.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    res = get()
    import lmstyle as lm
    from matplotlib.colors import LinearSegmentedColormap
    lm.setup(accent="9A6B12")
    fig, ax = lm.figure("text", aspect=0.62)
    A = np.array([res["acc"][str(L)] for L in res["depths"]])   # (depths, sw2)
    nx, ny = len(res["sw2"]), len(res["depths"])
    cm = LinearSegmentedColormap.from_list("acc", ["#F7F4EC", "#E8D3A3", lm.ACCENT])
    im = ax.imshow(A, origin="lower", aspect="auto", cmap=cm, vmin=0.1, vmax=1.0,
                   extent=(-0.5, nx - 0.5, -0.5, ny - 0.5))
    for i in range(ny):
        for j in range(nx):
            ax.text(j, i, f"{A[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                    color="white" if A[i, j] > 0.7 else lm.INK)
    # theory: 6 * xi_c, drawn on the index axes by interpolation
    fine = np.linspace(min(res["sw2"]), max(res["sw2"]), 200)
    xi = np.array([mf.depth_scale(s, res["sb2"]) for s in fine])
    xi6 = np.clip(6 * xi, 0, 1e4)
    xs = np.interp(fine, res["sw2"], np.arange(nx))
    ys = np.interp(xi6, res["depths"], np.arange(ny), left=-0.5 - 1, right=ny)
    ok = xi6 < 400
    ax.plot(xs[ok], ys[ok], color=lm.CORAL, lw=1.6, ls="--")
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xticks(range(nx), [f"{s:g}" for s in res["sw2"]])
    ax.set_yticks(range(ny), [str(L) for L in res["depths"]])
    ax.set_xlabel(r"weight variance $\sigma_w^2$  (critical value 1.76 at $\sigma_b^2=0.05$)")
    ax.set_ylabel("depth $L$ (layers)")
    ax.plot([0.0, 0.08], [1.06, 1.06], transform=ax.transAxes, color=lm.CORAL, lw=1.6, ls="--",
            clip_on=False)
    ax.text(0.10, 1.06, r"$6\,\xi$, the mean-field depth limit", transform=ax.transAxes,
            color=lm.CORAL, fontsize=8.5, va="center")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("training accuracy", fontsize=8)
    cb.outline.set_visible(False)
    lm.save(fig, __file__, "ch05_trainable")
