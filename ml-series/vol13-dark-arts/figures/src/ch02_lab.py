"""Chapter 2 (Vol 13) experiment helpers. Importing this file runs nothing.

train_batch() trains K copies of the model organism side by side with jax.vmap
(the trick Chapter 1's helpers also use). Unlike org.train(), every copy may
have its own seed, peak LR, schedule, warmup, init scale, weight decay, Adam
betas and clipping threshold: we re-implement the organism's AdamW step with
those as per-copy numbers. With all of them at their defaults it is the same
arithmetic as org.make_step(cfg) for optimizer="adamw" (checked in
check_against_organism()). Architecture, batch size and step count are shared.

The organism (lab/organism.py) is imported and used unchanged.
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))

import organism as org  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

ACCENT = "9A6B12"
HP_KEYS = ("beta1", "beta2", "weight_decay", "grad_clip")


def _stack(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def make_vstep(cfg):
    """AdamW step with per-copy hyperparameters, vmapped over copies."""
    eps = cfg.eps

    def step(p, m, v, t, x, y, lr, b1, b2, wd, clip):
        (loss, nll), g = jax.value_and_grad(lambda q: org.loss_fn(cfg, q, x, y), has_aux=True)(p)
        gnorm = jnp.sqrt(sum((u ** 2).sum() for u in jax.tree_util.tree_leaves(g)))
        scale = jnp.where(clip > 0, jnp.minimum(1.0, clip / (gnorm + 1e-6)), 1.0)
        g = jax.tree_util.tree_map(lambda u: u * scale, g)
        m = jax.tree_util.tree_map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
        v = jax.tree_util.tree_map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
        upd = jax.tree_util.tree_map(
            lambda m_, v_: (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps), m, v)
        p = jax.tree_util.tree_map(
            lambda w, u: w - lr * u - (lr * wd * w if w.ndim == 2 else 0.0), p, upd)
        return p, m, v, nll, gnorm

    return jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0)))


def train_batch(cfg, runs, verbose=True, keep_head=150, every=10):
    """Train len(runs) organisms in lockstep.

    runs: list of dicts overriding Config fields per copy. Allowed keys:
      seed, data_seed, lr, schedule, warmup, cooldown, init_std, beta1, beta2,
      weight_decay, grad_clip.
    Returns a list of result dicts (JSON-able): final_val, diverged, the first
    keep_head per-step train losses / grad norms, and every-`every`-step means.
    """
    cfgs = [cfg.replace(**r) for r in runs]
    K = len(cfgs)
    P = _stack([org.init_params(c, jax.random.PRNGKey(c.seed)) for c in cfgs])
    M = jax.tree_util.tree_map(jnp.zeros_like, P)
    V = jax.tree_util.tree_map(jnp.zeros_like, P)
    hp = {k: jnp.asarray([getattr(c, k) for c in cfgs], jnp.float32) for k in HP_KEYS}
    vstep = make_vstep(cfg)
    its = [org.batches(c, "train", np.random.default_rng(1000 + (c.seed if c.data_seed < 0 else c.data_seed)))
           for c in cfgs]
    tl = np.zeros((cfg.steps, K)); gn = np.zeros((cfg.steps, K))
    t0 = time.time()
    for s in range(cfg.steps):
        xs, ys = zip(*(next(it) for it in its))
        lr = jnp.asarray([org.lr_at(c, s) for c in cfgs], jnp.float32)
        P, M, V, nll, g = vstep(P, M, V, jnp.asarray(s + 1, jnp.float32), jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys)), lr,
                                hp["beta1"], hp["beta2"], hp["weight_decay"], hp["grad_clip"])
        tl[s] = np.asarray(nll); gn[s] = np.asarray(g)
        if verbose and (s + 1) % 50 == 0:
            print(f"  step {s + 1}/{cfg.steps} {time.time() - t0:.0f}s  loss {np.nanmean(tl[s]):.3f}", flush=True)
    vals = evaluate_many(cfg, P)
    out = []
    n = cfg.steps // every
    for k, (c, r) in enumerate(zip(cfgs, runs)):
        bad = ~np.isfinite(tl[:, k]) | (tl[:, k] > 50)
        div = bool(bad.any())
        out.append(dict(run=r, final_val=float("nan") if div else float(vals[k]), diverged=div,
                        head_train=tl[:keep_head, k].tolist(), head_gn=gn[:keep_head, k].tolist(),
                        train_mean=tl[: n * every, k].reshape(n, every).mean(1).tolist(),
                        gn_mean=gn[: n * every, k].reshape(n, every).mean(1).tolist(),
                        every=every, steps=cfg.steps))
    print(f"  batch of {K} done in {time.time() - t0:.0f}s", flush=True)
    return out


def evaluate_many(cfg, P, n_batches=8):
    """The organism's fixed validation batches (same as org.evaluate), for every copy."""
    f = jax.jit(jax.vmap(lambda p, x, y: org.loss_fn(cfg.replace(z_loss=0.0), p, x, y)[1],
                         in_axes=(0, None, None)))
    it = org.batches(cfg, "val", np.random.default_rng(12345), B=64)
    return np.mean([np.asarray(f(P, *next(it))) for _ in range(n_batches)], axis=0)


def evaluate(cfg, p, n_batches=8):
    return float(evaluate_many(cfg, _stack([p]), n_batches)[0])


def wsd_branches(cfg, branches, warm=12):
    """One constant-LR run with cooldown branches (the WSD trick).

    At each branch point b we copy the state and decay the LR linearly to 0 over
    b/4 steps, so the branch is exactly a WSD run of horizon H = 1.25 b (80%
    stable, 20% cooldown). Returns val loss with and without the cooldown."""
    step = org.make_step(cfg)
    p = org.init_params(cfg, jax.random.PRNGKey(cfg.seed)); opt = org.init_opt(p)
    it = org.batches(cfg, "train", np.random.default_rng(1000 + cfg.seed))
    res = dict(d_model=cfg.d_model, n_params=org.n_params(cfg), branch=[], horizon=[],
               val_const=[], val_cool=[], cool_curves=[])
    tl = []
    t0 = time.time()
    for s in range(max(branches)):
        lr = cfg.lr * min(1.0, (s + 1) / warm)
        p, opt, _, nll, _, _ = step(p, opt, *next(it), lr)
        tl.append(float(nll))
        if s + 1 in branches:
            b = s + 1
            q, o = p, opt
            itc = org.batches(cfg, "train", np.random.default_rng(5000 + 7 * b + cfg.seed))
            cd = b // 4
            ctl = []
            for k in range(cd):
                q, o, _, n2, _, _ = step(q, o, *next(itc), cfg.lr * (1 - (k + 1) / cd))
                ctl.append(float(n2))
            res["branch"].append(b); res["horizon"].append(b + cd)
            res["val_const"].append(evaluate(cfg, p)); res["val_cool"].append(evaluate(cfg, q))
            res["cool_curves"].append(ctl)
            print(f"  d={cfg.d_model} branch {b}: const {res['val_const'][-1]:.3f} "
                  f"cooled {res['val_cool'][-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    tl = np.array(tl); n = len(tl) // 10
    res["train_const"] = tl[: n * 10].reshape(n, 10).mean(1).tolist()
    return res


def steps_to_target(cfg, max_examples, target, warm=20, window=512):
    """Constant LR (after a short warmup) until the mean train loss over a window of
    `window` sequences drops below `target`, or the example budget is spent."""
    step = org.make_step(cfg)
    p = org.init_params(cfg, jax.random.PRNGKey(cfg.seed)); opt = org.init_opt(p)
    it = org.batches(cfg, "train", np.random.default_rng(1000 + cfg.seed))
    B = cfg.batch_size
    win = max(1, window // B)
    tl, wins = [], []
    t0 = time.time()
    for s in range(max_examples // B):
        lr = cfg.lr * min(1.0, (s + 1) / warm)
        p, opt, _, nll, _, _ = step(p, opt, *next(it), lr)
        tl.append(float(nll))
        if len(tl) % win == 0:
            wins.append(float(np.mean(tl[-win:])))
            if wins[-1] < target:
                break
    print(f"  B={B}: {len(tl)} steps, last window {wins[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return dict(B=B, lr=cfg.lr, win_steps=win, win_means=wins)


def noise_scale(cfg, checkpoints, b_small=8, b_big=256, reps_small=16, reps_big=4, chunk=256):
    """Gradient noise scale B_simple = tr(Sigma)/|G|^2 along a default training run,
    estimated from squared gradient norms at two batch sizes (McCandlish et al. 2018, App. A)."""
    step = org.make_step(cfg)
    gfun = jax.jit(jax.grad(lambda p, x, y: org.loss_fn(cfg, p, x, y)[1]))
    sq = lambda g: float(sum((u ** 2).sum() for u in jax.tree_util.tree_leaves(g)))
    p = org.init_params(cfg, jax.random.PRNGKey(cfg.seed)); opt = org.init_opt(p)
    it = org.batches(cfg, "train", np.random.default_rng(1000 + cfg.seed))
    res = dict(step=[], Gs=[], Gb=[], G2=[], S=[], Bsimple=[], train=[], b_small=b_small, b_big=b_big)
    tl = []
    for s in range(cfg.steps + 1):
        if s in checkpoints:
            r = np.random.default_rng(777 + s)
            its = org.batches(cfg, "train", r, B=b_small)
            itb = org.batches(cfg, "train", r, B=min(b_big, chunk))
            gs = float(np.mean([sq(gfun(p, *next(its))) for _ in range(reps_small)]))

            def big_grad():  # mean gradient over b_big sequences, in chunks
                k = max(1, b_big // chunk)
                gsum = gfun(p, *next(itb))
                for _ in range(k - 1):
                    gsum = jax.tree_util.tree_map(jnp.add, gsum, gfun(p, *next(itb)))
                return jax.tree_util.tree_map(lambda u: u / k, gsum)
            gb = float(np.mean([sq(big_grad()) for _ in range(reps_big)]))
            G2 = (b_big * gb - b_small * gs) / (b_big - b_small)
            S = (gs - gb) / (1 / b_small - 1 / b_big)
            for k, v in zip(("step", "Gs", "Gb", "G2", "S", "Bsimple"), (s, gs, gb, G2, S, S / G2)):
                res[k].append(v)
            res["train"].append(float(np.mean(tl[-20:])) if tl else math.log(org.VOCAB))
            print(f"  noise scale at step {s}: {S / G2:.1f}", flush=True)
        if s == cfg.steps:
            break
        p, opt, _, nll, _, _ = step(p, opt, *next(it), org.lr_at(cfg, s))
        tl.append(float(nll))
    return res


def noise_scale_spread(cfg, checkpoints, b=32, K=64):
    """B_simple = tr(Sigma)/|G|^2 from the spread of K independent minibatch gradients of size b.

    With g_1..g_K the minibatch gradients and gbar their mean,
        tr(Sigma)/b  ~  sum_k |g_k - gbar|^2 / (K - 1)        (unbiased)
        |G|^2        ~  |gbar|^2 - tr(Sigma)/(b K)             (unbiased)
    This is the two-batch-size estimator of McCandlish et al. (2018) with b' = bK, but it
    uses all K small gradients for the variance and needs one small batch in memory at a time.
    """
    step = org.make_step(cfg)
    gfun = jax.jit(jax.grad(lambda p, x, y: org.loss_fn(cfg, p, x, y)[1]))
    sq = lambda g: float(sum((u ** 2).sum() for u in jax.tree_util.tree_leaves(g)))
    p = org.init_params(cfg, jax.random.PRNGKey(cfg.seed)); opt = org.init_opt(p)
    it = org.batches(cfg, "train", np.random.default_rng(1000 + cfg.seed))
    res = dict(step=[], G2=[], S=[], Bsimple=[], train=[], b=b, K=K)
    tl = []
    for s in range(cfg.steps + 1):
        if s in checkpoints:
            its = org.batches(cfg, "train", np.random.default_rng(777 + s), B=b)
            gsum, sqsum = None, 0.0
            for _ in range(K):
                g = gfun(p, *next(its))
                sqsum += sq(g)
                gsum = g if gsum is None else jax.tree_util.tree_map(jnp.add, gsum, g)
            gbar2 = sq(gsum) / K ** 2
            var_b = (sqsum - K * gbar2) / (K - 1)       # tr(Sigma)/b
            S = b * var_b
            G2 = gbar2 - var_b / K
            for k, v in zip(("step", "G2", "S", "Bsimple"), (s, G2, S, S / G2)):
                res[k].append(v)
            res["train"].append(float(np.mean(tl[-20:])) if tl else math.log(org.VOCAB))
            print(f"  noise scale at step {s}: {S / G2:.1f}  (|G|^2={G2:.3g}, trS={S:.3g})", flush=True)
        if s == cfg.steps:
            break
        p, opt, _, nll, _, _ = step(p, opt, *next(it), org.lr_at(cfg, s))
        tl.append(float(nll))
    return res


def check_against_organism(steps=30):
    """The vmapped step reproduces org.train() for default hyperparameters."""
    cfg = org.Config(d_model=16, steps=steps, eval_every=10 ** 9)
    ref = org.train(cfg)["train_loss"]
    mine = train_batch(cfg, [dict(seed=0)], verbose=False)[0]["head_train"]
    return float(np.max(np.abs(np.array(ref) - np.array(mine[:steps]))))
