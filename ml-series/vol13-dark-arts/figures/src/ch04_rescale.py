"""Ch 4: same function, different sharpness (Dinh et al. 2017, on the organism).

Experiment (cached in figures/data/ch04_rescale.json): train the default
organism for 300 steps. In every attention block multiply the query weights
by a, the key weights by 1/a, the value weights by a and the output
projection by 1/a. Queries and keys only meet through q.k and values only
through proj(v), so the network computes exactly the same function for every
a > 0. For each a we record the loss on a fixed batch of 64 training
sequences and the top Hessian eigenvalue (20 Lanczos iterations).
Figure: ch04_rescale.pdf.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import *  # noqa: F401,F403
import lmstyle as lm

SCALES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def rescale(p, a, d):
    q = dict(p)
    q["blocks"] = []
    for bp in p["blocks"]:
        b = dict(bp)
        s = jnp.concatenate([jnp.full(d, a), jnp.full(d, 1 / a), jnp.full(d, a)])
        b["qkv"] = bp["qkv"] * s[None, :]
        b["proj"] = bp["proj"] / a
        q["blocks"].append(b)
    return q


def experiment():
    cfg = org.Config(steps=300, seed=0)
    log, p = org.train(cfg, return_params=True)
    tr, _ = org.corpus()
    rng = np.random.default_rng(5)
    ix = rng.integers(0, len(tr) - 65, size=64)
    X = np.stack([tr[i:i + 64] for i in ix]).astype(np.int32)
    Y = np.stack([tr[i + 1:i + 65] for i in ix]).astype(np.int32)
    hvp = hvp_fn(cfg, X, Y)
    L = jax.jit(lambda q: org.loss_fn(cfg, q, X, Y)[1])
    out = {"scale": SCALES, "loss": [], "lam": [], "val": log["final_val"]}
    for a in SCALES:
        q = rescale(p, a, cfg.d_model)
        out["loss"].append(float(L(q)))
        out["lam"].append(lanczos_extremes(hvp, q, iters=20)[1])
        print(a, out["loss"][-1], out["lam"][-1], flush=True)
    return out


if __name__ == "__main__":
    data = org.cached("ch04_rescale", experiment)
    lm.setup(accent="9A6B12")
    fig, ax = lm.figure("text", aspect=0.5)
    s = np.array(data["scale"])
    ax.loglog(s, data["lam"], "-o", color=lm.ACCENT, ms=4, lw=1.6)
    ax.set_xlabel(r"rescaling factor $a$ (queries, values $\times a$; keys, output $\times 1/a$)")
    ax.set_ylabel(r"sharpness $\lambda_{\max}$", color=lm.ACCENT)
    import matplotlib.ticker as mt
    ax.xaxis.set_minor_locator(mt.NullLocator()); ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.set_xticks(s); ax.set_xticklabels([r"$\frac{1}{8}$", r"$\frac{1}{4}$", r"$\frac{1}{2}$", "1", "2", "4", "8"])
    ax.set_yticks([20, 50, 100, 200]); ax.set_yticklabels(["20", "50", "100", "200"])
    ax.set_ylim(14, 320)
    ax.text(1, 17, f"{min(data['lam']):.0f}", ha="center", va="top", fontsize=7.5, color=lm.ACCENT)
    ax.text(7.2, max(data["lam"]), f"{max(data['lam']):.0f}", ha="right", va="center", fontsize=7.5, color=lm.ACCENT)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(s, data["loss"], "--s", color=lm.TEAL, ms=3, lw=1.2)
    ax2.set_ylim(min(data["loss"]) - 0.5, max(data["loss"]) + 0.5)
    ax2.set_ylabel("loss on the batch", color=lm.TEAL)
    ax2.text(0.62, data["loss"][3] + 0.04, "loss: the same at every $a$", ha="center", va="bottom",
             fontsize=7.5, color=lm.TEAL)
    ax2.tick_params(axis="y", colors=lm.TEAL)
    lm.save(fig, __file__, "ch04_rescale")
