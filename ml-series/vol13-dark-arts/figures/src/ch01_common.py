"""Shared helpers for the Chapter 1 figures (Vol 13).

Running this file does nothing; the figure scripts import it.

train_many() trains K copies of the model organism side by side, using
jax.vmap over the organism's own (unchanged) update step. Each copy may
have its own init seed, data seed and peak learning rate; everything else
must be shared. Each copy follows exactly the recipe of org.train() (same
initialisation, same batches, same schedule, same evaluation batches); the
only difference is that K small runs share one batched computation, which
is several times faster on a busy CPU than K separate runs.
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

ACCENT = "9A6B12"


def _stack(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def _unstack(tree, k):
    return jax.tree_util.tree_map(lambda x: x[k], tree)


def train_many(cfg, seeds, data_seeds=None, lrs=None, perturb=None,
               every_step_eval=False, keep_params=False, batch_fn=None,
               snap_steps=None, iters=None, verbose=True):
    """Train len(seeds) organisms in lockstep. Returns a list of logs.

    seeds      : init seeds (one per run)
    data_seeds : data-order seeds (default: same as seeds, like org.train)
    lrs        : peak learning rates (default: cfg.lr for all)
    perturb    : optional fn(k, params) -> params applied to run k at init
    batch_fn   : optional fn(k, x, y, step) -> (x, y) to edit run k's batch
    """
    K = len(seeds)
    data_seeds = list(seeds) if data_seeds is None else list(data_seeds)
    lrs = [cfg.lr] * K if lrs is None else list(lrs)
    params = []
    for k, s in enumerate(seeds):
        p = org.init_params(cfg, jax.random.PRNGKey(s))
        if perturb is not None:
            p = perturb(k, p)
        params.append(p)
    P = _stack(params)
    m0 = jax.tree_util.tree_map(jnp.zeros_like, P)
    v0 = jax.tree_util.tree_map(jnp.zeros_like, P)
    step = org.make_step(cfg)
    vstep = jax.jit(jax.vmap(step, in_axes=(0, (0, 0, None), 0, 0, 0),
                             out_axes=(0, (0, 0, None), 0, 0, 0, 0)))
    its = iters if iters is not None else [
        org.batches(cfg, "train", np.random.default_rng(1000 + ds)) for ds in data_seeds]

    # evaluation: the organism's fixed validation batches
    ev_rng = np.random.default_rng(12345)
    ev_it = org.batches(cfg, "val", ev_rng, B=64)
    ev_batches = [next(ev_it) for _ in range(cfg.eval_batches)]
    ev_cfg = cfg.replace(z_loss=0.0)
    ev_f = jax.jit(jax.vmap(lambda p, x, y: org.loss_fn(ev_cfg, p, x, y)[1], in_axes=(0, None, None)))

    def evaluate(P):
        return np.mean([np.asarray(ev_f(P, x, y)) for x, y in ev_batches], axis=0)

    logs = [dict(step=[], train_loss=[], grad_norm=[], update_rms=[], lr=[],
                 eval_step=[], val_loss=[], diverged=False,
                 config=dict(seed=int(seeds[k]), data_seed=int(data_seeds[k]), lr=float(lrs[k])))
            for k in range(K)]
    opt = (m0, v0, 0)
    sched = [cfg.replace(lr=l) for l in lrs]
    snaps = [(0, P)] if keep_params else []
    snap_steps = set(snap_steps) if snap_steps is not None else None
    for s in range(cfg.steps):
        xs, ys = [], []
        for k, it in enumerate(its):
            x, y = next(it)
            if batch_fn is not None:
                x, y = batch_fn(k, x, y, s)
            xs.append(x); ys.append(y)
        lr_now = jnp.asarray([org.lr_at(c, s) for c in sched], dtype=jnp.float32)
        P, opt, loss, nll, gn, ur = vstep(P, opt, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys)), lr_now)
        nll = np.asarray(nll); gn = np.asarray(gn); ur = np.asarray(ur)
        for k in range(K):
            lg = logs[k]
            lg["step"].append(s); lg["train_loss"].append(float(nll[k]))
            lg["grad_norm"].append(float(gn[k])); lg["update_rms"].append(float(ur[k]))
            lg["lr"].append(float(lr_now[k]))
            if not math.isfinite(float(nll[k])) or nll[k] > 50:
                lg["diverged"] = True
        if verbose and (s + 1) % 100 == 0:
            print(f"  step {s + 1}/{cfg.steps}  loss {nll.mean():.3f}", flush=True)
        if every_step_eval or (s + 1) % cfg.eval_every == 0 or s == cfg.steps - 1:
            vl = evaluate(P)
            for k in range(K):
                logs[k]["eval_step"].append(s + 1); logs[k]["val_loss"].append(float(vl[k]))
        if keep_params and (((s + 1) in snap_steps) if snap_steps is not None
                            else ((s + 1) % cfg.eval_every == 0)):
            snaps.append((s + 1, P))
    for lg in logs:
        lg["final_val"] = lg["val_loss"][-1] if not lg["diverged"] else float("nan")
    if keep_params:
        return logs, P, snaps
    return logs


def sample(cfg, p, prompt, n=200, temperature=1.0, seed=0):
    """Draw n characters from the organism after a prompt (lower-case text)."""
    rng = np.random.default_rng(seed)
    ids = [org._STOI[c] for c in prompt]
    f = jax.jit(lambda p, x: org.forward(cfg, p, x))
    for _ in range(n):
        ctx = np.array(ids[-cfg.seq_len:], dtype=np.int32)[None]
        logits = np.asarray(f(p, ctx))[0, -1] / temperature
        pr = np.exp(logits - logits.max()); pr /= pr.sum()
        ids.append(int(rng.choice(len(pr), p=pr)))
    return org.decode(ids)


if __name__ == "__main__":
    pass
