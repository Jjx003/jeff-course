"""Ch 4: the edge of stability in a clean setting.

Experiment (cached in figures/data/ch04_eos_mlp.json): full-batch gradient
descent on a fixed set of 1000 next-character examples (context 3, one-hot)
with a tanh MLP (two hidden layers of width 128) and squared-error loss on
one-hot targets, the setting in which Cohen et al. (2021) first saw the
effect most cleanly. Step sizes eta in {0.1, 0.2, 0.4}, 3000 steps. Every 25
steps the top Hessian eigenvalue by power iteration on Hessian-vector products
(warm-started).
Figure: ch04_eos_mlp.pdf.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_charmlp import *  # noqa: F401,F403
import lmstyle as lm

ETAS = [0.1, 0.2, 0.4]
W, C, N, STEPS = 128, 3, 1000, 3000


def experiment():
    X, Yi = windows(C, N, "train", seed=3)
    Xo = np.zeros((N, C * V), np.float32)
    Xo[np.arange(N)[:, None], X + np.arange(C) * V] = 1
    Y = np.eye(V, dtype=np.float32)[Yi]

    def init(k):
        k1, k2, k3 = jax.random.split(k, 3)
        return [jax.random.normal(k1, (C * V, W)) / np.sqrt(C),
                jax.random.normal(k2, (W, W)) / np.sqrt(W),
                jax.random.normal(k3, (W, V)) / np.sqrt(W)]

    def loss(p):
        h = jnp.tanh(Xo @ p[0]); h = jnp.tanh(h @ p[1])
        return 0.5 * jnp.mean(jnp.sum((h @ p[2] - Y) ** 2, -1))
    g = jax.jit(jax.grad(loss)); Lf = jax.jit(loss)

    @jax.jit
    def hvp(p, v):
        return jax.jvp(jax.grad(loss), (p,), (v,))[1]

    def lam(p, v, it):
        for _ in range(it):
            hv = hvp(p, v); n = jnp.sqrt(sum(jnp.sum(x * x) for x in hv)); v = [x / n for x in hv]
        return float(sum(jnp.sum(a * b) for a, b in zip(v, hvp(p, v)))), v
    out = {}
    for eta in ETAS:
        p = init(jax.random.PRNGKey(0)); v = [jnp.ones_like(x) for x in p]
        d = {"loss": [], "lam_step": [], "lam": []}
        for s in range(STEPS + 1):
            if s % 25 == 0:
                l, v = lam(p, v, 30 if s == 0 else 8)
                d["lam_step"].append(s); d["lam"].append(l)
            d["loss"].append(float(Lf(p)))
            if s < STEPS:
                p = [a - eta * b for a, b in zip(p, g(p))]
        out[str(eta)] = d
        print(eta, d["lam"][-1], d["loss"][-1], flush=True)
    return out


if __name__ == "__main__":
    data = org.cached("ch04_eos_mlp", experiment)
    lm.setup(accent="9A6B12")
    fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw={"wspace": 0.28})
    cols = {0.1: lm.BLUE, 0.2: lm.ACCENT, 0.4: lm.CORAL}
    for e in ETAS:
        d = data[str(e)]
        a1.plot(d["loss"], color=cols[e], lw=1.0)
        a2.plot(d["lam_step"], d["lam"], color=cols[e], lw=1.4)
        a2.axhline(2 / e, color=cols[e], lw=0.8, ls=":")
    a1.set_yscale("log"); a1.set_ylim(0.1, 1.0)
    for e, f in [(0.1, 1.0), (0.2, 1.05), (0.4, 0.95)]:
        a1.text(3060, data[str(e)]["loss"][-1] * f, rf"$\eta={e}$", color=cols[e], fontsize=7.5,
                ha="left", va="center")
    a1.set_xlim(-60, 3750); a1.set_xticks([0, 1000, 2000, 3000])
    a1.set_xlabel("step"); a1.set_ylabel("training loss (log scale)")
    a1.set_title("(a) loss", loc="left")
    a2.set_ylim(0, 22)
    a2.set_xlabel("step"); a2.set_ylabel(r"sharpness $\lambda_{\max}$")
    a2.set_title(r"(b) sharpness; dotted lines at $2/\eta$", loc="left")
    for e, y in [(0.1, 17.5), (0.2, 10.6), (0.4, 5.6)]:
        a2.text(2980, y, rf"$\eta={e}$", color=cols[e], fontsize=7.5, ha="right", va="bottom")
    lm.save(fig, __file__, "ch04_eos_mlp")
