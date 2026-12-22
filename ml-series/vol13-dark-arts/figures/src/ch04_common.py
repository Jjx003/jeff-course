"""Shared helpers for the Chapter 4 (Strange Landscapes) experiments.

Not a figure script: running it does nothing. The ch04_*.py figure scripts
import it for a hand-written training loop around lab/organism.py that can
fork runs, keep an EMA of the weights, interpolate between weight vectors and
measure the top Hessian eigenvalue with Hessian-vector products.
Nothing in organism.py is changed; we only call its public pieces.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import organism as org  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves


def lerp(p0, p1, a):
    """(1 - a) p0 + a p1, leaf by leaf."""
    return tmap(lambda x, y: (1 - a) * x + a * y, p0, p1)


def val_batches(n=12, B=64, T=64, seed=12345):
    rng = np.random.default_rng(seed)
    _, val = org.corpus()
    out = []
    for _ in range(n):
        ix = rng.integers(0, len(val) - T - 1, size=B)
        x = np.stack([val[i:i + T] for i in ix]).astype(np.int32)
        y = np.stack([val[i + 1:i + T + 1] for i in ix]).astype(np.int32)
        out.append((x, y))
    return out


def make_eval(cfg, n=12):
    vb = val_batches(n, T=cfg.seq_len)
    f = jax.jit(lambda p, x, y: org.loss_fn(cfg.replace(z_loss=0.0), p, x, y)[1])

    def ev(p):
        return float(np.mean([f(p, x, y) for x, y in vb]))

    def ev_ens(p1, p2):
        g = jax.jit(lambda a, b, x, y: _ens_nll(cfg, a, b, x, y))
        return float(np.mean([g(p1, p2, x, y) for x, y in vb]))
    return ev, ev_ens


def _ens_nll(cfg, p1, p2, x, y):
    l1 = jax.nn.log_softmax(org.forward(cfg, p1, x), -1)
    l2 = jax.nn.log_softmax(org.forward(cfg, p2, x), -1)
    lp = jnp.logaddexp(l1, l2) - math.log(2.0)
    return -jnp.take_along_axis(lp, y[..., None], -1)[..., 0].mean()


def const_lr(peak, warm=10):
    return lambda s: peak * min(1.0, (s + 1) / warm)


class Runner:
    """Train with organism's step function, but in our own loop so that we can
    fork, checkpoint and keep an EMA."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.step = org.make_step(cfg)

    def run(self, p, opt, start, n, lr_fn, data_seed, ema=None, ema_decay=0.99,
            ckpts=(), every=0, ev=None):
        rng = np.random.default_rng(1000 + data_seed)
        it = org.batches(self.cfg, "train", rng)
        saved, curve = {}, []
        for s in range(start, start + n):
            if s in ckpts:
                saved[s] = (p, opt)
            x, y = next(it)
            p, opt, *_ = self.step(p, opt, x, y, lr_fn(s))
            if ema is not None:
                # decay ramps up as in TensorFlow's ExponentialMovingAverage,
                # so the average is not dragged towards the initial weights
                dk = min(ema_decay, (1 + s) / (10 + s))
                ema = tmap(lambda e, w: dk * e + (1 - dk) * w, ema, p)
            if every and (s + 1) % every == 0 and ev is not None:
                row = {"step": s + 1, "raw": ev(p)}
                if ema is not None:
                    row["ema"] = ev(ema)
                curve.append(row)
        if start + n in ckpts:
            saved[start + n] = (p, opt)
        return p, opt, ema, saved, curve


def hvp_fn(cfg, x, y):
    loss = lambda p: org.loss_fn(cfg, p, x, y)[1]
    g = jax.grad(loss)

    @jax.jit
    def hvp(p, v):
        return jax.jvp(g, (p,), (v,))[1]
    return hvp


def tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(leaves(a), leaves(b)))


def top_eig(hvp, p, v=None, iters=20, key=0):
    """Power iteration for the top Hessian eigenvalue. Returns (lam, v)."""
    if v is None:
        ks = jax.random.split(jax.random.PRNGKey(key), len(leaves(p)))
        flat, tdef = jax.tree_util.tree_flatten(p)
        v = jax.tree_util.tree_unflatten(tdef, [jax.random.normal(k, x.shape) for k, x in zip(ks, flat)])
    lam = 0.0
    for _ in range(iters):
        nv = math.sqrt(float(tree_dot(v, v)))
        v = tmap(lambda t: t / nv, v)
        hv = hvp(p, v)
        lam = float(tree_dot(v, hv))
        v = hv
    nv = math.sqrt(float(tree_dot(v, v)))
    return lam, tmap(lambda t: t / nv, v)


def lanczos_extremes(hvp, p, iters=20, key=0):
    """Smallest and largest Hessian eigenvalue estimates via plain Lanczos
    (no reorthogonalisation; fine for the extremes with ~20 steps)."""
    from jax.flatten_util import ravel_pytree
    flat, unravel = ravel_pytree(p)
    q = jax.random.normal(jax.random.PRNGKey(key), flat.shape)
    q = q / jnp.linalg.norm(q)
    q_prev = jnp.zeros_like(q)
    alphas, betas = [], []
    beta = 0.0
    for _ in range(iters):
        w = ravel_pytree(hvp(p, unravel(q)))[0]
        a = float(jnp.vdot(w, q))
        w = w - a * q - beta * q_prev
        beta = float(jnp.linalg.norm(w))
        alphas.append(a); betas.append(beta)
        if beta < 1e-10:
            break
        q_prev, q = q, w / beta
    Tm = np.diag(alphas) + np.diag(betas[:-1], 1) + np.diag(betas[:-1], -1)
    ev = np.linalg.eigvalsh(Tm)
    return float(ev[0]), float(ev[-1])


if __name__ == "__main__":
    pass
