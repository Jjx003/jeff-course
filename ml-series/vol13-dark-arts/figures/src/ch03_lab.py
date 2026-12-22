"""Shared helpers for the Chapter 3 (Inside the Optimizer) experiments.

Not a figure script: running it does nothing. The ch03_*.py figure scripts
import it. It re-implements organism.py's training step so that many runs of
the *same architecture* (different learning rates, weight decays, betas,
epsilons and seeds) can be trained side by side with jax.vmap, and so that we
can poke at things organism.py does not expose: weight norms during training,
Adam with an L2 penalty instead of decoupled decay, per-matrix learning-rate
and initialisation multipliers (for muP), and the raw updates themselves.
Nothing in organism.py is changed; we only call its public pieces
(init_params, loss_fn, batches, lr_at, corpus, cached). With default settings
train_many reproduces organism.train (checked while writing the chapter).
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

tmap = jax.tree_util.tree_map
leaves = jax.tree_util.tree_leaves

# Leaves whose RMS we track (block 0 and the last block).
TRACK = ("wte", "head", "qkv", "proj", "fc", "fc_out")


def _named(p):
    """Flat dict name -> array for a param tree (blocks as b{i}.name)."""
    out = {"wte": p["wte"], "wpe": p["wpe"]}
    if "head" in p:
        out["head"] = p["head"]
    for i, b in enumerate(p["blocks"]):
        for k in ("qkv", "proj", "fc", "fc_out"):
            out[f"b{i}.{k}"] = b[k]
    return out


def val_batches(cfg, n=8):
    """Exactly the batches organism.evaluate uses."""
    rng = np.random.default_rng(12345)
    it = org.batches(cfg, "val", rng, B=64)
    return [next(it) for _ in range(n)]


def _muon_dir(path, m_, v_, eps, b1):
    name = jax.tree_util.keystr(path)
    if m_.ndim == 2 and "blocks" in name:
        o = org._newton_schulz(m_)
        return o * max(1.0, m_.shape[0] / m_.shape[1]) ** 0.5 * 0.2 * math.sqrt(max(m_.shape))
    return m_ / (jnp.sqrt(v_) + eps) * (1 - b1)


def make_step(cfg, opt="adamw", lr_mult=None):
    """One optimiser step for ONE run; hyper = dict of scalars (lr, wd, b1, b2, eps).

    opt: "adamw" (organism's), "adam_l2" (L2 penalty added to the gradient
    after clipping, no decoupled decay), "sign", "sgd", "momentum", "muon".
    lr_mult: optional pytree (same structure as params) of python floats
    multiplying each leaf's learning rate (and therefore its decay too).
    """

    def step(p, m, v, t, x, y, lrfac, h):
        (loss, nll), g = jax.value_and_grad(lambda q: org.loss_fn(cfg, q, x, y), has_aux=True)(p)
        gnorm = jnp.sqrt(sum((a ** 2).sum() for a in leaves(g)))
        if cfg.grad_clip:
            g = tmap(lambda a: a * jnp.minimum(1.0, cfg.grad_clip / (gnorm + 1e-6)), g)
        dm = tmap(lambda a: a.ndim == 2, p)
        if opt == "adam_l2":
            g = tmap(lambda a, w, d: a + h["wd"] * w if d else a, g, p, dm)
        b1, b2, eps = h["b1"], h["b2"], h["eps"]
        if opt in ("adamw", "adam_l2"):
            m = tmap(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
            v = tmap(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
            upd = tmap(lambda m_, v_: (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps), m, v)
        elif opt == "sgd":
            upd = g
        elif opt == "momentum":
            m = tmap(lambda m_, g_: b1 * m_ + g_, m, g)
            upd = m
        elif opt == "sign":
            m = tmap(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
            upd = tmap(jnp.sign, m)
        elif opt == "muon":
            m = tmap(lambda m_, g_: b1 * m_ + g_, m, g)
            v = tmap(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
            upd = jax.tree_util.tree_map_with_path(lambda pa, m_, v_: _muon_dir(pa, m_, v_, eps, b1), m, v)
        else:
            raise ValueError(opt)
        lr = h["lr"] * lrfac
        mult = lr_mult if lr_mult is not None else tmap(lambda a: 1.0, p)
        wd = 0.0 if opt == "adam_l2" else h["wd"]
        p = tmap(lambda w, u, d, k: w - lr * k * u - (lr * k * wd * w if d else 0.0), p, upd, dm, mult)
        urms = jnp.sqrt(sum(((lr * k * u) ** 2).sum() for u, k in zip(leaves(upd), leaves(mult)))
                        / sum(u.size for u in leaves(upd)))
        return p, m, v, nll, gnorm, urms

    return step


def train_many(cfg, variants, opt="adamw", lr_mult=None, init_mult=None,
               norm_every=0, eval_every=None, callback=None, verbose=True):
    """Train len(variants) copies of cfg's architecture side by side.

    variants: list of dicts; keys (all optional) lr, wd (or weight_decay),
    beta1 (or b1), beta2 (or b2), eps, seed, data_seed. Missing keys default to cfg's values.
    Returns a list of logs (dicts of lists), one per variant.
    callback(step, P, M, V, logs) is called at each evaluation with the
    stacked (leading axis = variant) parameters and optimiser moments.
    """
    V = len(variants)
    hv = {k: np.array([float(var.get(k, var.get(n, getattr(cfg, n)))) for var in variants], np.float32)
          for k, n in (("lr", "lr"), ("wd", "weight_decay"), ("b1", "beta1"), ("b2", "beta2"), ("eps", "eps"))}
    seeds = [int(var.get("seed", cfg.seed)) for var in variants]
    dseeds = [int(var.get("data_seed", s if cfg.data_seed < 0 else cfg.data_seed)) for var, s in zip(variants, seeds)]
    ps = [org.init_params(cfg, jax.random.PRNGKey(s)) for s in seeds]
    if init_mult is not None:
        ps = [tmap(lambda a, k: a * k, q, init_mult) for q in ps]
    P = tmap(lambda *a: jnp.stack(a), *ps)
    M = tmap(jnp.zeros_like, P)
    Vv = tmap(jnp.zeros_like, P)
    step1 = make_step(cfg, opt, lr_mult)
    vstep = jax.jit(jax.vmap(step1, in_axes=(0, 0, 0, None, 0, 0, None, 0)))
    vb = val_batches(cfg)
    ev1 = lambda p, x, y: org.loss_fn(cfg.replace(z_loss=0.0), p, x, y)[1]
    vev = jax.jit(jax.vmap(ev1, in_axes=(0, None, None)))
    its = [org.batches(cfg, "train", np.random.default_rng(1000 + d)) for d in dseeds]
    eval_every = eval_every or cfg.eval_every
    logs = [dict(train_loss=[], grad_norm=[], update_rms=[], eval_step=[], val_loss=[],
                 norm_step=[], norms={}, diverged=False, variant=var) for var in variants]
    alive = np.ones(V, bool)
    t0 = time.time()
    hj = {k: jnp.asarray(a) for k, a in hv.items()}
    for s in range(cfg.steps):
        lrfac = org.lr_at(cfg.replace(lr=1.0), s)
        xs, ys = zip(*(next(it) for it in its))
        x, y = jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys))
        P, M, Vv, nll, gn, ur = vstep(P, M, Vv, s + 1, x, y, lrfac, hj)
        nll, gn, ur = np.asarray(nll), np.asarray(gn), np.asarray(ur)
        for i in range(V):
            if not alive[i]:
                continue
            logs[i]["train_loss"].append(float(nll[i]))
            logs[i]["grad_norm"].append(float(gn[i]))
            logs[i]["update_rms"].append(float(ur[i]))
            if not math.isfinite(nll[i]) or nll[i] > 50:
                logs[i]["diverged"] = True
                alive[i] = False
        if norm_every and ((s + 1) % norm_every == 0 or s == 0):
            named = _named(P)
            for i in range(V):
                logs[i]["norm_step"].append(s + 1)
                for k, a in named.items():
                    logs[i]["norms"].setdefault(k, []).append(float(jnp.sqrt((a[i] ** 2).mean())))
        if (s + 1) % eval_every == 0 or s == cfg.steps - 1:
            vl = np.mean([np.asarray(vev(P, jnp.asarray(xv), jnp.asarray(yv))) for xv, yv in vb], axis=0)
            for i in range(V):
                logs[i]["eval_step"].append(s + 1)
                logs[i]["val_loss"].append(float(vl[i]) if alive[i] else float("nan"))
            if callback:
                callback(s + 1, P, M, Vv, logs)
        if not alive.any():
            break
    for i in range(V):
        vl = logs[i]["val_loss"]
        logs[i]["final_val"] = vl[-1] if vl and alive[i] and math.isfinite(vl[-1]) else float("nan")
    if verbose:
        print(f"  trained {V} runs x {cfg.steps} steps in {time.time() - t0:.0f}s")
    return logs


def slim(logs, every=10):
    """Shrink per-step curves for caching."""
    out = []
    for lg in logs:
        d = dict(lg)
        for k in ("train_loss", "grad_norm", "update_rms"):
            d[k] = lg[k][::every]
        out.append(d)
    return out


# --------------------------------------------------------------------------
# The experiments (each cached as figures/data/ch03_<name>.json)
# --------------------------------------------------------------------------
BASE = org.Config()          # the organism, untouched: 600 steps, AdamW
EPS_GRID = [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def _groups(cfg, variants, size=5, **kw):
    out = []
    for i in range(0, len(variants), size):
        out += train_many(cfg, variants[i:i + size], **kw)
    return out


def _internals(step, P, M, Vv, b1=0.9, b2=0.95, eps=1e-8, i=0):
    """Adam's per-coordinate state for variant i, summarised."""
    mh = [np.asarray(a[i]).ravel() / (1 - b1 ** step) for a in leaves(M)]
    vh = [np.asarray(a[i]).ravel() / (1 - b2 ** step) for a in leaves(Vv)]
    mh, vh = np.concatenate(mh), np.concatenate(vh)
    rv = np.sqrt(vh)
    r = mh / (rv + eps)
    lv = np.log10(np.maximum(rv, 1e-14))
    out = {"step": step,
           "ratio_hist": np.histogram(np.abs(r), bins=np.linspace(0, 2, 81))[0].tolist(),
           "ratio_rms": float(np.sqrt((r ** 2).mean())),
           "ratio_mean_abs": float(np.abs(r).mean()),
           "sqrtv_hist": np.histogram(lv, bins=np.linspace(-12, 0, 97))[0].tolist(),
           "frac_below": {f"{e:g}": float((rv < e).mean()) for e in EPS_GRID},
           "n": int(rv.size)}
    spectra = {}
    for blk, name in ((1, "fc"), (1, "qkv"), (0, "proj")):
        m = np.asarray(M["blocks"][blk][name][i]) / (1 - b1 ** step)
        v = np.asarray(Vv["blocks"][blk][name][i]) / (1 - b2 ** step)
        adam = m / (np.sqrt(v) + eps)
        ns = np.asarray(org._newton_schulz(jnp.asarray(m)))
        spectra[f"b{blk}.{name}"] = {k: np.linalg.svd(a, compute_uv=False).tolist()
                                     for k, a in (("momentum", m), ("adam", adam), ("sign", np.sign(m)), ("muon", ns))}
    out["spectra"] = spectra
    return out


def exp_knobs():
    """Adam's three knobs on the organism: eps, beta1, beta2 (+ seeds)."""
    vs = [dict(seed=s) for s in (0, 1, 2)]
    vs += [dict(eps=e) for e in EPS_GRID if e != 1e-8]
    vs += [dict(beta1=b) for b in (0.0, 0.5, 0.98)]
    vs += [dict(beta2=b) for b in (0.8, 0.99, 0.999)]
    snaps = []

    def cb(step, P, M, Vv, logs):
        if step in (50, 300, 600) and len(logs) and logs[0]["variant"] == vs[0]:
            snaps.append(_internals(step, P, M, Vv))
    logs = _groups(BASE, vs, callback=cb)
    return {"runs": slim(logs, 5), "internals": snaps}


def exp_knobs_seeds():
    """Seeds 1 and 2 for the knob settings whose effect we make claims about."""
    vs = [dict(eps=1e-4, seed=s) for s in (1, 2)]
    vs += [dict(beta1=0.0, seed=s) for s in (1, 2)]
    vs += [dict(beta2=0.999, seed=s) for s in (1, 2)]
    return {"runs": slim(_groups(BASE, vs, size=6), 5)}


def _sweep_then_seeds(cfg, opt, lrs, **kw):
    logs = _groups(cfg, [dict(lr=x) for x in lrs], opt=opt, **kw)
    best = lrs[int(np.nanargmin([l["final_val"] for l in logs]))]
    logs += _groups(cfg, [dict(lr=best, seed=s) for s in (1, 2)], opt=opt, **kw)
    return {"lrs": lrs, "best_lr": best, "runs": slim(logs, 5)}


def exp_adam_lr():
    return _sweep_then_seeds(BASE, "adamw", [1.5e-3, 6e-3, 1.2e-2])


def exp_sign():
    return _sweep_then_seeds(BASE, "sign", [2.5e-4, 5e-4, 1e-3, 2e-3])


def exp_muon():
    return _sweep_then_seeds(BASE, "muon", [1.5e-3, 3e-3, 6e-3, 1.2e-2])


def exp_adam_more():
    """AdamW's top rate had one bad seed: add seeds at 6e-3 and probe 2.4e-2."""
    vs = [dict(lr=6e-3, seed=1), dict(lr=6e-3, seed=2), dict(lr=2.4e-2)]
    return {"runs": slim(_groups(BASE, vs), 5)}


def exp_muon_hi():
    """Muon's best rate was at the top of the first grid: extend it upwards."""
    vs = [dict(lr=2.4e-2), dict(lr=4.8e-2), dict(lr=2.4e-2, seed=1), dict(lr=2.4e-2, seed=2)]
    return {"runs": slim(_groups(BASE, vs, opt="muon"), 5)}


def exp_sign_hi():
    """Sign descent's best rate was at the top of its first grid: extend it."""
    vs = [dict(lr=4e-3), dict(lr=8e-3), dict(lr=4e-3, seed=1), dict(lr=4e-3, seed=2)]
    return {"runs": slim(_groups(BASE, vs, opt="sign"), 5)}


def exp_l2():
    """Adam + L2 penalty (coupled) vs AdamW; and no decay at all."""
    logs = _groups(BASE, [dict(wd=x) for x in (0.1, 0.01, 0.001)], opt="adam_l2", norm_every=25)
    logs += _groups(BASE, [dict(wd=0.0, seed=s) for s in (0, 1, 2)], norm_every=25)
    return {"runs": slim(logs, 5)}


def exp_default_norms():
    """The default organism (seed 0) once more, tracking weight RMS."""
    return {"runs": slim(train_many(BASE, [dict(seed=0)], norm_every=25), 5)}


THERMO = [(3e-3, 0.1), (3e-3, 0.4), (3e-3, 1.6), (6e-3, 0.8), (1.5e-3, 3.2)]


def exp_thermo():
    """Constant-LR AdamW at several (lr, wd); weight RMS tracked every 10 steps."""
    cfg = BASE.replace(schedule="constant")
    logs = _groups(cfg, [dict(lr=a, wd=b) for a, b in THERMO], norm_every=10)
    return {"pairs": THERMO, "runs": slim(logs, 5)}


def exp_thermo_seeds():
    """Seeds 1 and 2 for the three equal-product (lr, wd) pairs."""
    cfg = BASE.replace(schedule="constant")
    vs = [dict(lr=a, wd=b, seed=s) for a, b in THERMO[2:] for s in (1, 2)]
    return {"runs": slim(_groups(cfg, vs, size=6, norm_every=50), 5)}


if __name__ == "__main__":
    pass
