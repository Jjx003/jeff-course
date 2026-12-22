"""Shared helpers for the Chapter 5 figure scripts (no figure of its own).

Diagnostics that the organism does not log by itself: activation and
gradient RMS at every block output, attention maps, and output-logit
statistics. They re-implement organism.forward with hooks, reusing its
internals (_ln, the attention maths) so that nothing in lab/ changes.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import organism as org  # noqa: E402

ACCENT = "9A6B12"


def _attn_probs(cfg, bp, x):
    """Attention probabilities (B, h, T, T) and raw logits, as in organism._attn."""
    B, T, d = x.shape
    h = cfg.n_head
    q, k, v = jnp.split(x @ bp["qkv"], 3, axis=-1)
    q, k, v = (t.reshape(B, T, h, d // h).transpose(0, 2, 1, 3) for t in (q, k, v))
    if "qk_g" in bp:
        q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
        k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        att = (q @ k.transpose(0, 1, 3, 2)) * (jnp.exp(bp["qk_g"]) * math.sqrt(d // h))[None, :, None, None]
    else:
        if cfg.qk_norm:
            q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6) * math.sqrt(d // h)
            k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // h)
    mask = jnp.tril(jnp.ones((T, T), bool))
    logits = jnp.where(mask, att, -1e9)
    p = jax.nn.softmax(logits, axis=-1)
    y = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, d) @ bp["proj"]
    return y, p, jnp.where(mask, att, 0.0)


def forward_hooked(cfg, p, idx, deltas):
    """Like organism.forward, but adds deltas[l] to the stream after block l
    (deltas[0] after the embedding) so d loss / d delta = d loss / d stream."""
    B, T = idx.shape
    x = p["wte"][idx] + p["wpe"][:T] + deltas[0]
    streams, probs, raw = [x], [], []
    ln = org._ln
    for i, bp in enumerate(p["blocks"]):
        if cfg.norm == "pre":
            y, pr, r = _attn_probs(cfg, bp, ln(bp["ln1"], x))
            x = x + cfg.residual_scale * y
            x = x + cfg.residual_scale * (jax.nn.gelu(ln(bp["ln2"], x) @ bp["fc"]) @ bp["fc_out"])
        elif cfg.norm == "post":
            y, pr, r = _attn_probs(cfg, bp, x)
            x = ln(bp["ln1"], x + cfg.residual_scale * y)
            x = ln(bp["ln2"], x + cfg.residual_scale * (jax.nn.gelu(x @ bp["fc"]) @ bp["fc_out"]))
        else:
            y, pr, r = _attn_probs(cfg, bp, x)
            x = x + cfg.residual_scale * y
            x = x + cfg.residual_scale * (jax.nn.gelu(x @ bp["fc"]) @ bp["fc_out"])
        x = x + deltas[i + 1]
        streams.append(x)
        probs.append(pr)
        raw.append(r)
    if cfg.norm != "none":
        x = org._ln(p["ln_f"], x)
    head = p["wte"].T if cfg.tie_embeddings else p["head"]
    return x @ head, streams, probs, raw


def diagnostics(cfg, p, n_batch=4):
    """Dict of JSON-able diagnostics on a fixed validation batch."""
    rng = np.random.default_rng(777)
    x, y = next(org.batches(cfg, "val", rng, B=16 * n_batch))
    x, y = jnp.asarray(x), jnp.asarray(y)
    B, T = x.shape
    d = cfg.d_model
    deltas0 = [jnp.zeros((B, T, d)) for _ in range(cfg.n_layer + 1)]

    def loss_of(deltas):
        logits, streams, probs, raw = forward_hooked(cfg, p, x, deltas)
        logz = jax.nn.logsumexp(logits, axis=-1)
        nll = logz - jnp.take_along_axis(logits, y[..., None], -1)[..., 0]
        return nll.mean(), (logits, streams, probs, raw, logz)

    (loss, (logits, streams, probs, raw, logz)), g = jax.value_and_grad(loss_of, has_aux=True)(deltas0)
    rms = lambda t: float(jnp.sqrt((t ** 2).mean()))
    probs = jnp.stack(probs)                         # (L, B, h, T, T)
    ent = -(probs * jnp.log(probs + 1e-12)).sum(-1)  # (L, B, h, T)
    out = {
        "loss": float(loss),
        "stream_rms": [rms(s) for s in streams],
        "grad_rms": [rms(t) for t in g],
        "stream_max_by_pos": [np.asarray(jnp.abs(s).max(axis=(0, 2))).tolist() for s in streams],
        "stream_rms_by_pos": [np.asarray(jnp.sqrt((s ** 2).mean(axis=(0, 2)))).tolist() for s in streams],
        "attn_mean_map": np.round(np.asarray(probs.mean(axis=1)), 4).tolist(),       # (L, h, T, T)
        "attn_col0": np.asarray(probs[..., 0].mean(axis=1)).tolist(),   # (L, h, T)
        "attn_entropy": np.asarray(ent.mean(axis=(1, 3))).tolist(),     # (L, h)
        "attn_logit_max": [float(jnp.abs(r).max()) for r in raw],
        "out_logit_max": float(jnp.abs(logits).max()),
        "logz_mean": float(logz.mean()),
        "logz_rms": rms(logz),
    }
    return out


def run(cfg, diag_at=(), keep=("train_loss", "val_loss", "eval_step", "grad_norm", "final_val", "diverged", "n_params")):
    """Train cfg; record cheap per-eval internals; full diagnostics at init and end."""
    trace = {"eval_step": [], "attn_logit_max": [], "out_logit_max": [], "logz_mean": [],
             "attn_entropy": [], "resid_rms_last": []}
    idx = jnp.asarray(next(org.batches(cfg, "val", np.random.default_rng(5), B=16))[0])
    zeros = [jnp.zeros(idx.shape + (cfg.d_model,)) for _ in range(cfg.n_layer + 1)]

    @jax.jit
    def probe(params):
        logits, streams, probs, raw = forward_hooked(cfg, params, idx, zeros)
        ent = jnp.stack([-(pr * jnp.log(pr + 1e-12)).sum(-1).mean() for pr in probs])
        return (jnp.stack([jnp.abs(r).max() for r in raw]), jnp.abs(logits).max(),
                jax.nn.logsumexp(logits, -1).mean(), ent, jnp.sqrt((streams[-1] ** 2).mean()))

    def cb(step, params, log):
        # (organism's own attn_logit_max statistic is taken after the -1e9 causal
        # mask is applied, so it always reads 1e9; we measure it ourselves)
        am, om, lz, ent, rr = probe(params)
        trace["eval_step"].append(step)
        trace["attn_logit_max"].append(np.asarray(am).tolist())
        trace["out_logit_max"].append(float(om))
        trace["logz_mean"].append(float(lz))
        trace["attn_entropy"].append(np.asarray(ent).tolist())
        trace["resid_rms_last"].append(float(rr))

    p0 = org.init_params(cfg, jax.random.PRNGKey(cfg.seed))
    d0 = diagnostics(cfg, p0) if "init" in diag_at else None
    log, p = org.train(cfg, callback=cb, return_params=True)
    out = {k: log[k] for k in keep if k in log}
    # thin the per-step train loss to keep JSON small
    out["train_loss"] = [float(v) for v in log["train_loss"]]
    out["grad_norm"] = [float(v) for v in log["grad_norm"]]
    out["trace"] = trace
    if d0 is not None:
        out["diag_init"] = d0
    if "end" in diag_at and not log["diverged"]:
        out["diag_end"] = diagnostics(cfg, p)
    return out


def strip_maps(res):
    """Remove the big attention maps except where needed."""
    for k in ("diag_init", "diag_end"):
        if k in res and res[k] is not None:
            res[k].pop("attn_mean_map", None)
    return res


# --------------------------------------------------------------------------
# Experiments (each result is cached in figures/data/ch05_<name>.json, one
# entry per run, written after every run so that a sweep can be resumed)
# --------------------------------------------------------------------------
import json  # noqa: E402


def load(name):
    """Merge ch05_<name>.json and any ch05_<name>_<part>.json shards."""
    res = {}
    for path in sorted(org.DATA_DIR.glob(f"ch05_{name}*.json")):
        stem = path.stem[len(f"ch05_{name}"):]
        if stem == "" or stem.startswith("_part"):
            res.update(json.loads(path.read_text()))
    return res


def sweep(name, runs, refresh=False, part=None, only=None):
    """runs: dict key -> (cfg, diag_at, keep_maps). Returns dict key -> result.
    part: write to the shard ch05_<name>_part<part>.json (for parallel runners);
    only: restrict to these keys."""
    path = org.DATA_DIR / (f"ch05_{name}.json" if part is None else f"ch05_{name}_part{part}.json")
    res = {} if (refresh or not path.exists()) else json.loads(path.read_text())
    done = load(name)
    for key, (cfg, diag_at, keep_maps) in runs.items():
        if key in res or key in done or (only is not None and key not in only):
            continue
        r = run(cfg, diag_at=diag_at)
        if not keep_maps:
            strip_maps(r)
        res[key] = r
        path.write_text(json.dumps(res, default=float))
        print(f"[{name}] {key}: final {r.get('final_val')} diverged={r.get('diverged')}", flush=True)
    return res


PLACE_LRS = [1e-3, 3e-3, 1e-2, 3e-2]


def placement_runs():
    """Pre/post/no norm at depth 4: LR sweep, one extra seed at 3e-3, and no warmup."""
    base = org.Config(n_layer=4, steps=400)
    runs = {}
    for lr in (3e-3, 1e-2, 3e-2):
        for norm in ("pre", "post", "none"):
            runs[f"{norm}_lr{lr:g}_s0"] = (base.replace(norm=norm, lr=lr), ("init", "end"), False)
    for norm in ("pre", "post", "none"):
        runs[f"{norm}_lr0.003_s1"] = (base.replace(norm=norm, lr=3e-3, seed=1), ("end",), False)
    for norm in ("pre", "post"):
        runs[f"{norm}_lr0.003_s0_nowarm"] = (base.replace(norm=norm, lr=3e-3, warmup=0.0), (), False)
    return runs


SPIKE_LRS = [3e-3, 1e-2, 3e-2, 1e-1]


def spike_runs():
    """High-LR instabilities on the default 2-layer organism: base, QK-norm, z-loss."""
    base = org.Config()
    runs = {}
    for lr in (3e-2, 1e-1, 1e-2, 3e-3):
        runs[f"base_lr{lr:g}_s0"] = (base.replace(lr=lr), ("end",), False)
        runs[f"qk_lr{lr:g}_s0"] = (base.replace(lr=lr, qk_norm=True), ("end",), False)
        if lr >= 3e-2:
            runs[f"z_lr{lr:g}_s0"] = (base.replace(lr=lr, z_loss=1e-4), ("end",), False)
    for lr in (3e-2,):
        runs[f"base_lr{lr:g}_s1"] = (base.replace(lr=lr, seed=1), (), False)
        runs[f"qk_lr{lr:g}_s1"] = (base.replace(lr=lr, qk_norm=True, seed=1), (), False)
    return runs


def qkg_runs():
    """QK-norm with a learnable per-head temperature (see use_learned_qk_gain)."""
    base = org.Config()
    runs = {}
    for lr in (3e-2, 1e-1, 3e-3, 1e-2):
        runs[f"qkg_lr{lr:g}_s0"] = (base.replace(lr=lr), ("end",), False)
    runs["qkg_lr0.03_s1"] = (base.replace(lr=3e-2, seed=1), (), False)
    return runs


def sink_runs():
    """A longer 4-layer run probed at init and end, to look for sinks.
    (The full attention maps are not kept; the figure only needs the share on position 0.)"""
    base = org.Config(n_layer=4, steps=600, eval_every=100)
    return {"pre_lr0.003_long": (base, ("init", "end"), False)}


# --------------------------------------------------------------------------
# A QK-norm with a learnable temperature, patched in process-locally (the
# organism's own qk_norm makes every attention logit a cosine in [-1, 1],
# with no learnable gain). Here: logit = exp(g_head) * sqrt(d_head) * cos,
# with g initialised at 0, as RMSNorm-based QK-norm with unit gains gives.
# --------------------------------------------------------------------------
_orig_attn, _orig_init = org._attn, org.init_params


def _attn_qkg(cfg, bp, x, stats):
    if "qk_g" not in bp:
        return _orig_attn(cfg, bp, x, stats)
    B, T, d = x.shape
    h = cfg.n_head
    q, k, v = jnp.split(x @ bp["qkv"], 3, axis=-1)
    q, k, v = (t.reshape(B, T, h, d // h).transpose(0, 2, 1, 3) for t in (q, k, v))
    q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    att = (q @ k.transpose(0, 1, 3, 2)) * (jnp.exp(bp["qk_g"]) * math.sqrt(d // h))[None, :, None, None]
    mask = jnp.tril(jnp.ones((T, T), bool))
    stats.append(jnp.abs(jnp.where(mask, att, 0.0)).max())
    att = jax.nn.softmax(jnp.where(mask, att, -1e9), axis=-1)
    y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
    return y @ bp["proj"]


def _init_qkg(cfg, key):
    p = _orig_init(cfg, key)
    for bp in p["blocks"]:
        bp["qk_g"] = jnp.zeros(cfg.n_head)
    return p


def use_learned_qk_gain(on=True):
    org._attn = _attn_qkg if on else _orig_attn
    org.init_params = _init_qkg if on else _orig_init
