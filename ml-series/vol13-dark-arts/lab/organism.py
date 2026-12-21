"""The Volume 13 model organism: a tiny character-level GPT in JAX (CPU).

Every chapter of Vol 13 runs its experiments on this one small model, the
way biologists keep coming back to the fruit fly. It is deliberately small
(trains in tens of seconds on a laptop CPU) but has the parts of a real
language model: token + position embeddings, pre-norm attention/MLP blocks,
a residual stream, AdamW, warmup and decay.

Corpus: the LaTeX sources of Volumes 1-12 of this very series, stripped to
plain-ish text and lower-cased. It is ~5 MB of English about machine learning,
needs no download, and is the same for every reader.

Usage (from a figure script):

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "lab"))
    import organism as org
    cfg = org.Config(d_model=64, n_layer=2, lr=3e-3, steps=600, seed=0)
    log = org.train(cfg)          # dict of lists: step, train_loss, val_loss, ...
    print(log["val_loss"][-1])

Results of expensive sweeps should be cached with org.cached(name, fn), which
stores JSON in figures/data/ so that rebuilding a figure never retrains.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import pathlib
import re
import time

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError as e:  # pragma: no cover
    raise SystemExit("Vol 13 experiments need JAX: pip install jax optax") from e

HERE = pathlib.Path(__file__).resolve().parent
VOL = HERE.parent
SERIES = VOL.parent
DATA_DIR = VOL / "figures" / "data"

# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------
ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789.,;:'\"()-?!"
VOCAB = len(ALPHABET)
_STOI = {c: i for i, c in enumerate(ALPHABET)}


def _clean(tex: str) -> str:
    tex = re.sub(r"%.*", "", tex)
    tex = re.sub(r"\\begin\{(tikzpicture|lstlisting|align\*?|equation\*?)\}.*?\\end\{\1\}", " ", tex, flags=re.S)
    tex = re.sub(r"\$[^$]*\$", " x ", tex)
    tex = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", tex)
    tex = tex.replace("{", " ").replace("}", " ").replace("~", " ").replace("``", '"').replace("''", '"')
    tex = tex.lower()
    tex = "".join(c if c in _STOI else " " for c in tex)
    tex = re.sub(r"[ \t]+", " ", tex)
    tex = re.sub(r"\n\s*\n+", "\n", tex)
    return tex


@functools.lru_cache(maxsize=1)
def corpus() -> tuple[np.ndarray, np.ndarray]:
    """(train_ids, val_ids) as uint8 arrays. Vols 1-11 train, Vol 12 validates."""
    cache = DATA_DIR / "corpus.npy"
    if cache.exists():
        ids = np.load(cache)
    else:
        files = sorted(SERIES.glob("vol[01][0-9]-*/chapters/ch[0-9][0-9].tex"))
        files = [f for f in files if not f.parts[-3].startswith("vol13")]
        text = "\n".join(_clean(f.read_text(encoding="utf-8", errors="ignore")) for f in files)
        ids = np.frombuffer(bytes(_STOI[c] for c in text), dtype=np.uint8).copy()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, ids)
    n = int(len(ids) * 0.92)
    return ids[:n], ids[n:]


def decode(ids) -> str:
    return "".join(ALPHABET[int(i)] for i in ids)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Config:
    # architecture
    d_model: int = 64
    n_layer: int = 2
    n_head: int = 4
    seq_len: int = 64
    mlp_mult: int = 4
    norm: str = "pre"          # "pre" | "post" | "none"
    qk_norm: bool = False
    residual_scale: float = 1.0  # multiply each block's output before adding
    init_std: float = 0.02
    tie_embeddings: bool = False
    # optimisation
    optimizer: str = "adamw"   # "adamw" | "sgd" | "momentum" | "sign" | "muon"
    lr: float = 3e-3
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0     # 0 disables
    batch_size: int = 32
    steps: int = 600
    warmup: float = 0.02       # fraction of steps
    schedule: str = "cosine"   # "cosine" | "linear" | "constant" | "wsd"
    cooldown: float = 0.2      # fraction of steps for the WSD decay
    z_loss: float = 0.0
    label_noise: float = 0.0   # fraction of target tokens replaced at random
    train_tokens: int = 0      # >0: restrict training data to this many tokens (repetition)
    # bookkeeping
    seed: int = 0
    data_seed: int = -1        # -1: same as seed
    eval_every: int = 50
    eval_batches: int = 8

    def replace(self, **kw) -> "Config":
        return dataclasses.replace(self, **kw)


def n_params(cfg: Config) -> int:
    p = init_params(cfg, jax.random.PRNGKey(0))
    return int(sum(x.size for x in jax.tree_util.tree_leaves(p)))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def init_params(cfg: Config, key):
    d, L, V, T = cfg.d_model, cfg.n_layer, VOCAB, cfg.seq_len
    ks = iter(jax.random.split(key, 4 + 6 * L))
    s = cfg.init_std
    nrm = lambda k, shape, std=s: std * jax.random.normal(k, shape)
    p = {
        "wte": nrm(next(ks), (V, d)),
        "wpe": nrm(next(ks), (T, d)),
        "ln_f": {"g": jnp.ones(d), "b": jnp.zeros(d)},
        "blocks": [],
    }
    if not cfg.tie_embeddings:
        p["head"] = nrm(next(ks), (d, V))
    out_std = s / math.sqrt(2 * L)
    for _ in range(L):
        p["blocks"].append({
            "ln1": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            "ln2": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            "qkv": nrm(next(ks), (d, 3 * d)),
            "proj": nrm(next(ks), (d, d), out_std),
            "fc": nrm(next(ks), (d, cfg.mlp_mult * d)),
            "fc_out": nrm(next(ks), (cfg.mlp_mult * d, d), out_std),
        })
    return p


def _ln(p, x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * p["g"] + p["b"]


def _attn(cfg, bp, x, stats):
    B, T, d = x.shape
    h = cfg.n_head
    qkv = x @ bp["qkv"]
    q, k, v = jnp.split(qkv, 3, axis=-1)
    q, k, v = (t.reshape(B, T, h, d // h).transpose(0, 2, 1, 3) for t in (q, k, v))
    if cfg.qk_norm:
        q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6) * math.sqrt(d // h)
        k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // h)
    mask = jnp.tril(jnp.ones((T, T), bool))
    att = jnp.where(mask, att, -1e9)
    stats.append(jnp.abs(att).max())
    att = jax.nn.softmax(att, axis=-1)
    y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
    return y @ bp["proj"]


def forward(cfg: Config, p, idx, return_stats=False):
    """idx: (B, T) int -> logits (B, T, V). Optionally a dict of diagnostics."""
    B, T = idx.shape
    x = p["wte"][idx] + p["wpe"][:T]
    att_max = []
    resid_norms = []
    for bp in p["blocks"]:
        if cfg.norm == "pre":
            x = x + cfg.residual_scale * _attn(cfg, bp, _ln(bp["ln1"], x), att_max)
            x = x + cfg.residual_scale * (jax.nn.gelu(_ln(bp["ln2"], x) @ bp["fc"]) @ bp["fc_out"])
        elif cfg.norm == "post":
            x = _ln(bp["ln1"], x + cfg.residual_scale * _attn(cfg, bp, x, att_max))
            x = _ln(bp["ln2"], x + cfg.residual_scale * (jax.nn.gelu(x @ bp["fc"]) @ bp["fc_out"]))
        else:
            x = x + cfg.residual_scale * _attn(cfg, bp, x, att_max)
            x = x + cfg.residual_scale * (jax.nn.gelu(x @ bp["fc"]) @ bp["fc_out"])
        resid_norms.append(jnp.sqrt((x ** 2).mean()))
    if cfg.norm != "none":
        x = _ln(p["ln_f"], x)
    head = p["wte"].T if cfg.tie_embeddings else p["head"]
    logits = x @ head
    if return_stats:
        return logits, {"attn_logit_max": jnp.max(jnp.stack(att_max)),
                        "resid_rms": jnp.stack(resid_norms),
                        "logit_max": jnp.abs(logits).max()}
    return logits


def loss_fn(cfg: Config, p, x, y):
    logits = forward(cfg, p, x)
    logz = jax.nn.logsumexp(logits, axis=-1)
    nll = logz - jnp.take_along_axis(logits, y[..., None], -1)[..., 0]
    loss = nll.mean()
    if cfg.z_loss:
        loss = loss + cfg.z_loss * (logz ** 2).mean()
    return loss, nll.mean()


# --------------------------------------------------------------------------
# Optimisers (written out by hand so chapters can poke at their insides)
# --------------------------------------------------------------------------
def lr_at(cfg: Config, step: int) -> float:
    w = max(1, int(cfg.warmup * cfg.steps))
    if step < w:
        return cfg.lr * (step + 1) / w
    frac = (step - w) / max(1, cfg.steps - w)
    if cfg.schedule == "constant":
        return cfg.lr
    if cfg.schedule == "linear":
        return cfg.lr * (1 - frac)
    if cfg.schedule == "wsd":
        start = 1 - cfg.cooldown
        return cfg.lr if frac < start else cfg.lr * (1 - (frac - start) / cfg.cooldown)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * frac))


def _decay_mask(p):
    # decay every 2-D weight matrix; gains, biases are not decayed
    return jax.tree_util.tree_map(lambda x: x.ndim == 2, p)


def _newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (jnp.linalg.norm(g) + 1e-7)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        A = x @ x.T
        x = a * x + (b * A + c * A @ A) @ x
    return x.T if tr else x


def make_step(cfg: Config):
    @jax.jit
    def step(p, opt, x, y, lr):
        (loss, nll), g = jax.value_and_grad(lambda q: loss_fn(cfg, q, x, y), has_aux=True)(p)
        gnorm = jnp.sqrt(sum((t ** 2).sum() for t in jax.tree_util.tree_leaves(g)))
        if cfg.grad_clip:
            g = jax.tree_util.tree_map(lambda t: t * jnp.minimum(1.0, cfg.grad_clip / (gnorm + 1e-6)), g)
        m, v, t = opt
        t = t + 1
        b1, b2 = cfg.beta1, cfg.beta2
        if cfg.optimizer == "adamw":
            m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
            v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
            upd = jax.tree_util.tree_map(
                lambda m, v: (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + cfg.eps), m, v)
        elif cfg.optimizer == "sgd":
            upd = g
        elif cfg.optimizer == "momentum":
            m = jax.tree_util.tree_map(lambda m, g: b1 * m + g, m, g)
            upd = m
        elif cfg.optimizer == "sign":
            m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
            upd = jax.tree_util.tree_map(jnp.sign, m)
        elif cfg.optimizer == "muon":
            # Muon on hidden matrices, AdamW-style sign-ish update elsewhere
            m = jax.tree_util.tree_map(lambda m, g: b1 * m + g, m, g)
            v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)

            def u(path, m_, v_):
                name = jax.tree_util.keystr(path)
                if m_.ndim == 2 and "blocks" in name:
                    o = _newton_schulz(m_)
                    return o * max(1.0, m_.shape[0] / m_.shape[1]) ** 0.5 * 0.2 * math.sqrt(max(m_.shape))
                return m_ / (jnp.sqrt(v_) + cfg.eps) * (1 - b1)
            upd = jax.tree_util.tree_map_with_path(u, m, v)
        else:
            raise ValueError(cfg.optimizer)
        dm = _decay_mask(p)
        p = jax.tree_util.tree_map(
            lambda w, u, d: w - lr * u - (lr * cfg.weight_decay * w if d else 0.0), p, upd, dm)
        upd_rms = jnp.sqrt(sum(((lr * u) ** 2).sum() for u in jax.tree_util.tree_leaves(upd)))
        return p, (m, v, t), loss, nll, gnorm, upd_rms

    return step


def init_opt(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return (z, jax.tree_util.tree_map(jnp.zeros_like, p), 0)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def batches(cfg: Config, split: str, rng: np.random.Generator, B=None):
    train, val = corpus()
    ids = train if split == "train" else val
    if split == "train" and cfg.train_tokens:
        ids = ids[: cfg.train_tokens]
    B = B or cfg.batch_size
    T = cfg.seq_len
    while True:
        ix = rng.integers(0, len(ids) - T - 1, size=B)
        x = np.stack([ids[i:i + T] for i in ix]).astype(np.int32)
        y = np.stack([ids[i + 1:i + T + 1] for i in ix]).astype(np.int32)
        if split == "train" and cfg.label_noise:
            flip = rng.random(y.shape) < cfg.label_noise
            y = np.where(flip, rng.integers(0, VOCAB, size=y.shape), y).astype(np.int32)
        yield x, y


def evaluate(cfg: Config, p, n_batches=None) -> float:
    rng = np.random.default_rng(12345)
    it = batches(cfg, "val", rng, B=64)
    f = jax.jit(lambda p, x, y: loss_fn(cfg.replace(z_loss=0.0), p, x, y)[1])
    return float(np.mean([f(p, *next(it)) for _ in range(n_batches or cfg.eval_batches)]))


def train(cfg: Config, callback=None, return_params=False, params=None):
    """Train one model. Returns a log dict (lists, JSON-serialisable).

    Diverged runs (non-finite loss) stop early and are marked log["diverged"]=True.
    callback(step, params, log) is called at each eval, if given.
    """
    key = jax.random.PRNGKey(cfg.seed)
    p = params if params is not None else init_params(cfg, key)
    opt = init_opt(p)
    step = make_step(cfg)
    ds = cfg.seed if cfg.data_seed < 0 else cfg.data_seed
    it = batches(cfg, "train", np.random.default_rng(1000 + ds))
    log = {k: [] for k in ("step", "train_loss", "grad_norm", "update_rms", "lr")}
    log.update(eval_step=[], val_loss=[], diverged=False, n_params=int(sum(x.size for x in jax.tree_util.tree_leaves(p))),
               config=dataclasses.asdict(cfg))
    t0 = time.time()
    for s in range(cfg.steps):
        lr = lr_at(cfg, s)
        x, y = next(it)
        p, opt, loss, nll, gn, ur = step(p, opt, x, y, lr)
        loss = float(nll)
        log["step"].append(s); log["train_loss"].append(loss)
        log["grad_norm"].append(float(gn)); log["update_rms"].append(float(ur)); log["lr"].append(lr)
        if not math.isfinite(loss) or loss > 50:
            log["diverged"] = True
            break
        if (s + 1) % cfg.eval_every == 0 or s == cfg.steps - 1:
            log["eval_step"].append(s + 1); log["val_loss"].append(evaluate(cfg, p))
            if callback:
                callback(s + 1, p, log)
    log["seconds"] = time.time() - t0
    log["final_val"] = log["val_loss"][-1] if log["val_loss"] and not log["diverged"] else float("nan")
    return (log, p) if return_params else log


# --------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------
def cached(name: str, fn, refresh: bool = False):
    """Run fn() once and keep its JSON-able result in figures/data/<name>.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    out = fn()
    path.write_text(json.dumps(out, default=float))
    return out


if __name__ == "__main__":
    tr, va = corpus()
    print(f"corpus: {len(tr):,} train / {len(va):,} val chars, vocab {VOCAB}")
    cfg = Config(steps=300)
    print("params:", n_params(cfg))
    log = train(cfg)
    print(f"val loss {log['final_val']:.3f} (uniform = {math.log(VOCAB):.3f}) in {log['seconds']:.1f}s")
