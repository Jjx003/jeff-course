"""Ch 6: can gradient descent find the sawtooth? (theory vs realised expressivity)

Targets: Telgarsky's sawtooth f^k on [0,1] (2^k linear pieces), k = 2..6.
Two ReLU nets with the same 529 parameters:
  deep    1 -> 8 x 8 hidden layers -> 1   (can represent f^k exactly up to k = 8)
  shallow 1 -> 176 -> 1                    (at most 177 pieces: up to k = 7)
PyTorch-style init (He-uniform weights, uniform biases), full-batch Adam with
cosine decay, 6000 steps on 2048 grid points, LR in {1e-3, 3e-3, 1e-2},
seeds 0-2 (vmapped). We keep the final MSE, the number of linear pieces of the
learned function, and its values on a 512-point grid.
Cached in figures/data/ch06_sawtrain.json.
"""
import os, sys, json, pathlib
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np

DATA = HERE.parents[1] / "data" / "ch06_sawtrain.json"
KS = [2, 3, 4, 5, 6]
ARCHS = {"deep": [1] + [8] * 8 + [1], "shallow": [1, 176, 1]}
LRS = [1e-3, 3e-3, 1e-2]
SEEDS = [0, 1, 2]


def saw(x, k):
    for _ in range(k):
        x = np.minimum(2 * x, 2 - 2 * x)
    return x


def pieces(ps, x):
    h = x[:, None]; pats = []
    for W, b in ps[:-1]:
        a = h @ W + b; pats.append(a > 0); h = np.maximum(a, 0)
    P = np.concatenate(pats, 1)
    return 1 + int((P[1:] != P[:-1]).any(1).sum())


def experiment(steps=6000):
    import jax, jax.numpy as jnp, optax
    x = jnp.linspace(0, 1, 2048)
    xs = np.linspace(0, 1, 512); xfine = np.linspace(0, 1, 200001)
    part = DATA.with_suffix(".partial.json")          # resume after interruptions
    out = json.loads(part.read_text()) if part.exists() else []
    done = {(r["arch"], r["k"]) for r in out}
    for name, widths in ARCHS.items():
        def init(key):
            ps = []
            for a, b in zip(widths[:-1], widths[1:]):
                key, k1, k2 = jax.random.split(key, 3); lim = 1 / np.sqrt(a)
                ps.append((jax.random.uniform(k1, (a, b), minval=-lim, maxval=lim) * np.sqrt(6),
                           jax.random.uniform(k2, (b,), minval=-lim, maxval=lim)))
            return ps

        def f(ps, x):
            h = x[:, None]
            for W, b in ps[:-1]:
                h = jax.nn.relu(h @ W + b)
            return (h @ ps[-1][0] + ps[-1][1])[:, 0]
        opt = optax.adam(optax.cosine_decay_schedule(1.0, steps, 0.05))   # LR applied outside

        def train(key, lr, y):
            ps = init(key); st = opt.init(ps)

            def body(c, _):
                ps, st = c
                l, g = jax.value_and_grad(lambda q: ((f(q, x) - y) ** 2).mean())(ps)
                u, st = opt.update(g, st, ps)
                return (jax.tree_util.tree_map(lambda p, u: p + lr * u, ps, u), st), l
            (ps, _), ls = jax.lax.scan(body, (ps, st), None, length=steps)
            return ps, ls[-1]
        grid = [(lr, s) for lr in LRS for s in SEEDS]
        keys = jnp.stack([jax.random.PRNGKey(s) for _, s in grid]); lrs = jnp.array([lr for lr, _ in grid])
        run = jax.jit(jax.vmap(train, in_axes=(0, 0, None)))
        for k in KS:
            if (name, k) in done:
                continue
            y = jnp.array(saw(np.array(x), k))
            PS, L = run(keys, lrs, y)
            for i, (lr, s) in enumerate(grid):
                ps = [(np.array(W[i]), np.array(b[i])) for W, b in PS]
                h = xs[:, None]
                for W, b in ps[:-1]:
                    h = np.maximum(h @ W + b, 0)
                pred = (h @ ps[-1][0] + ps[-1][1])[:, 0]
                out.append(dict(arch=name, k=k, lr=lr, seed=s, mse=float(L[i]),
                                pieces=pieces(ps, xfine), pred=pred.round(4).tolist()))
            part.write_text(json.dumps(out))
            print(name, k, flush=True)
    part.unlink()
    return out


def plot():
    import lmstyle as lm
    lm.setup(accent="9A6B12")
    res = json.loads(DATA.read_text())
    best = {}
    for a in ARCHS:
        for k in KS:
            best[a, k] = min(LRS, key=lambda lr: np.mean([r["mse"] for r in res if r["arch"] == a and r["k"] == k and r["lr"] == lr]))
    fig = lm.plt.figure(figsize=(6.4, 2.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], hspace=0.85, wspace=0.42)
    xs = np.linspace(0, 1, 512)
    for row, k in enumerate([3, 5]):
        for col, (a, c) in enumerate([("deep", lm.CORAL), ("shallow", lm.BLUE)]):
            ax = fig.add_subplot(gs[row, col])
            ax.plot(xs, saw(xs, k), color=lm.GRAY, lw=0.9, alpha=0.7)
            r = min((r for r in res if r["arch"] == a and r["k"] == k and r["lr"] == best[a, k]), key=lambda r: r["seed"])
            ax.plot(xs, r["pred"], color=c, lw=1.4)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_ylim(-0.12, 1.12)
            lab = "deep 8×8" if a == "deep" else "shallow 1×176"
            ax.set_title(f"{lab}, target $t^{{({k})}}$", fontsize=8, loc="left", pad=11)
            ax.text(0.0, 1.03, f"learned: {r['pieces']} pieces (target {2**k})", transform=ax.transAxes,
                    ha="left", fontsize=6.5, color=c)
    ax = fig.add_subplot(gs[:, 2])
    for a, c, lab in [("deep", lm.CORAL, "deep 8×8"), ("shallow", lm.BLUE, "shallow 1×176")]:
        for k in KS:
            m = [r["mse"] for r in res if r["arch"] == a and r["k"] == k and r["lr"] == best[a, k]]
            off = -0.12 if a == "deep" else 0.12
            ax.scatter([k + off] * len(m), m, color=c, s=11, alpha=0.8, zorder=3)
        ax.plot(KS, [np.mean([r["mse"] for r in res if r["arch"] == a and r["k"] == k and r["lr"] == best[a, k]]) for k in KS],
                color=c, lw=1.2, alpha=0.8)
    ax.axhline(1 / 12, color=lm.GRAY, lw=0.8, ls=":")
    ax.text(2, 1 / 12 + 0.004, "predict the mean (1/12)", fontsize=7, color=lm.GRAY)
    ax.text(5.1, 0.012, "shallow", color=lm.BLUE, fontsize=7.5)
    ax.text(2.0, 0.062, "deep", color=lm.CORAL, fontsize=7.5)
    ax.set_xticks(KS); ax.set_xlabel("target $t^{(k)}$ ($2^k$ pieces)")
    ax.set_ylabel("final training MSE"); ax.set_ylim(-0.004, 0.1)
    ax.set_title("best LR per point, 3 seeds", fontsize=8, loc="left")
    lm.save(fig, __file__, "ch06_sawtrain")


if __name__ == "__main__":
    if not DATA.exists():
        DATA.write_text(json.dumps(experiment()))
    plot()
