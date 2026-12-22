"""Volume 13, Chapter 8: reinforcement learning on the model organism.

Two experiments on the tiny character-level GPT of lab/organism.py:

1. bf16 sampler vs fp32 learner. Sample 40-character texts with a bfloat16
   copy of the model (a stand-in for a fast inference engine) and score the
   same texts with the float32 model (the trainer). Per-token and
   per-sequence log importance ratios.

2. Reward hacking in miniature (in the spirit of Gao, Schulman & Hilton 2022).
   GOLD reward: the fraction of a sample's characters that spell DISTINCT
   real words (a word is real if it has 3+ letters and occurs at least 5
   times in the training corpus, or is one of a few common short words). PROXY reward: a ridge regression
   on character unigram + bigram frequencies, fitted to the gold reward on
   4,096 samples from the base model, like a reward model trained on the base
   model's outputs. REINFORCE with a leave-one-out baseline then maximises
   proxy - beta * KL(policy || base), and we watch the gold reward.

The base organism is org.Config(steps=1500, seed=0). Results are cached in
figures/data/ch08_*.json; model weights are never saved in the repository
(set CH08_BASE=/path/to/base.pkl to reuse a pickled base model).
Run: python3 ch08_orglab.py bf16 | hack
"""
from __future__ import annotations

import collections
import math
import os
import pathlib
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "lab"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ch08_lab as lab  # noqa: E402

L = 40                                    # characters per sample


def _jax():
    import jax
    import jax.numpy as jnp
    import optax
    import organism as org
    return jax, jnp, optax, org


def base_model():
    jax, jnp, optax, org = _jax()
    path = os.environ.get("CH08_BASE")
    if path and pathlib.Path(path).exists():
        return jax.tree_util.tree_map(jnp.asarray, pickle.load(open(path, "rb")))
    _, p = org.train(org.Config(steps=1500, seed=0), return_params=True)
    return p


def make_sampler(dtype_name="float32"):
    """Sample L characters after a newline, with a KV cache; also return the sampler's log-probs."""
    jax, jnp, optax, org = _jax()
    cfg = org.Config()
    dtype = getattr(jnp, dtype_name)

    def ln(p, x, eps=1e-5):
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / jnp.sqrt(var + eps) * p["g"] + p["b"]

    def sample(p, key, B):
        p = jax.tree_util.tree_map(lambda x: x.astype(dtype), p)
        d, h = cfg.d_model, cfg.n_head
        dh, nl = d // h, len(p["blocks"])
        Kc = jnp.zeros((nl, B, h, L, dh), dtype)
        Vc = jnp.zeros((nl, B, h, L, dh), dtype)

        def step(carry, t):
            Kc, Vc, tok, key = carry
            x = p["wte"][tok] + p["wpe"][t]
            for i, bp in enumerate(p["blocks"]):
                q, k, v = jnp.split(ln(bp["ln1"], x) @ bp["qkv"], 3, -1)
                q, k, v = (z.reshape(B, h, dh) for z in (q, k, v))
                Kc = Kc.at[i, :, :, t].set(k)
                Vc = Vc.at[i, :, :, t].set(v)
                att = jnp.einsum("bhd,bhtd->bht", q, Kc[i]) / math.sqrt(dh)
                att = jax.nn.softmax(jnp.where(jnp.arange(L)[None, None] <= t, att, -1e4), -1)
                x = x + jnp.einsum("bht,bhtd->bhd", att, Vc[i]).reshape(B, d) @ bp["proj"]
                x = x + jax.nn.gelu(ln(bp["ln2"], x) @ bp["fc"]) @ bp["fc_out"]
            logits = (ln(p["ln_f"], x) @ p["head"]).astype(jnp.float32)
            key, k = jax.random.split(key)
            nxt = jax.random.categorical(k, logits)
            lp = jax.nn.log_softmax(logits)[jnp.arange(B), nxt]
            return (Kc, Vc, nxt, key), (nxt, lp)

        init = (Kc, Vc, jnp.zeros((B,), jnp.int32), key)
        _, (toks, lps) = jax.lax.scan(step, init, jnp.arange(L))
        return jnp.concatenate([jnp.zeros((B, 1), jnp.int32), toks.T], 1), lps.T

    return jax.jit(sample, static_argnums=(2,))


def make_scorer():
    """Per-token log-probs of given texts under the float32 training forward pass."""
    jax, jnp, optax, org = _jax()
    cfg = org.Config()

    def tok_logp(p, buf):
        lp = jax.nn.log_softmax(org.forward(cfg, p, buf[:, :-1]), -1)
        return jnp.take_along_axis(lp, buf[:, 1:, None], -1)[..., 0]
    return tok_logp


# ----------------------------------------------------------------------------
# 1. bf16 sampler, fp32 learner
# ----------------------------------------------------------------------------
def exp_bf16():
    jax, jnp, optax, org = _jax()
    base = base_model()
    score = jax.jit(make_scorer())
    out = {}
    for name in ("float32", "bfloat16"):
        buf, lp_s = make_sampler(name)(base, jax.random.PRNGKey(0), 1024)
        lr = np.asarray(score(base, buf)) - np.asarray(lp_s)     # log pi_learner - log mu_sampler
        cum = np.cumsum(lr, 1)
        out[name] = dict(tok_logratio=lr[:256].ravel().tolist(),
                         seq_std=[float(cum[:, j].std()) for j in range(L)],
                         seq_mean=[float(cum[:, j].mean()) for j in range(L)],
                         w40=np.exp(cum[:, -1]).tolist())
    return out


# ----------------------------------------------------------------------------
# 2. Reward hacking
# ----------------------------------------------------------------------------
_VOCAB = None


def real_words():
    global _VOCAB
    if _VOCAB is None:
        _, _, _, org = _jax()
        tr, _ = org.corpus()
        cnt = collections.Counter(re.findall(r"[a-z]+", org.decode(tr[:2_000_000])))
        _VOCAB = {w for w, c in cnt.items() if c >= 5 and len(w) >= 3} | SHORT
    return _VOCAB


SHORT = set("a i an as at be by do he if in is it me my no of on or so to up us we".split())


def gold_str(s: str) -> float:
    """Characters spelling distinct real words / length (a cut-off last word does not count)."""
    ws = re.findall(r"[a-z]+", s)
    if not s.endswith(" ") and ws:
        ws = ws[:-1]
    vocab = real_words()
    seen = {w for w in ws if w in vocab}
    return sum(len(w) for w in seen) / len(s)


def gold(bufs):
    _, _, _, org = _jax()
    return np.array([gold_str(org.decode(b[1:])) for b in np.asarray(bufs)])


def feats(bufs):
    _, _, _, org = _jax()
    V = org.VOCAB
    x = np.asarray(bufs)[:, 1:]
    n, T = x.shape
    U = np.zeros((n, V))
    Bg = np.zeros((n, V * V))
    for j in range(T):
        U[np.arange(n), x[:, j]] += 1
    for j in range(T - 1):
        Bg[np.arange(n), x[:, j] * V + x[:, j + 1]] += 1
    return np.c_[np.concatenate([U, Bg], 1) / T, np.ones(n)]


def fit_proxy(base, sampler, n=4096, lam=0.1, seed=7):
    jax, jnp, optax, org = _jax()
    keys = jax.random.split(jax.random.PRNGKey(seed), n // 256)
    bufs = np.concatenate([np.asarray(sampler(base, k, 256)[0]) for k in keys])
    g = gold(bufs)
    F = feats(bufs)
    m = 3 * n // 4                                # fit on 3/4, report held-out correlation
    w = np.linalg.solve(F[:m].T @ F[:m] + lam * np.eye(F.shape[1]), F[:m].T @ g[:m])
    corr = float(np.corrcoef(F[m:] @ w, g[m:])[0, 1])
    w = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ g)
    return w, corr, float(g.mean())


def rl_run(base, w, sampler, beta=0.0, seed=0, iters=80, B=48, lr=3e-4, log_every=4,
           keep=(0, 20, 40, 60, 80)):
    jax, jnp, optax, org = _jax()
    tok_logp = make_scorer()
    seq_logp = jax.jit(lambda p, b: tok_logp(p, b).sum(-1))
    grad = jax.jit(jax.grad(lambda p, b, adv: -(tok_logp(p, b).sum(-1) * adv).mean()))
    p = base
    opt = optax.adam(lr)
    st = opt.init(p)
    key = jax.random.PRNGKey(1000 + seed)
    logs, samples = [], {}
    for it in range(iters + 1):
        key, k = jax.random.split(key)
        buf = sampler(p, k, B)[0]
        lpc = np.asarray(seq_logp(p, buf))
        kl = lpc - np.asarray(seq_logp(base, buf))   # per-sample estimate of KL(policy || base)
        prox = feats(buf) @ w
        if it % log_every == 0:
            logs.append(dict(it=it, proxy=float(prox.mean()), gold=float(gold(buf).mean()),
                             kl=float(kl.mean())))
            if it in keep:
                samples[str(it)] = [org.decode(b[1:]) for b in np.asarray(buf[:8])]
            print(beta, seed, logs[-1], flush=True)
        if it == iters:
            break
        R = prox - beta * kl
        adv = R - (R.sum() - R) / (B - 1)            # leave-one-out baseline
        upd, st = opt.update(grad(p, buf, jnp.asarray(adv)), st, p)
        p = optax.apply_updates(p, upd)
    return dict(logs=logs, samples=samples)


BETAS = (0.0, 0.01, 0.03)
SEEDS = (0, 1, 2)


def _proxy():
    base = base_model()
    w, corr, g0 = fit_proxy(base, make_sampler("float32"))
    return dict(w=w.tolist(), corr=corr, gold_base=g0)


def exp_hack_run(beta, seed):
    base = base_model()
    w = np.array(lab.cached("hack_proxy", _proxy)["w"])
    return rl_run(base, w, make_sampler("float32"), beta=beta, seed=seed)


def load_hack():
    """All runs, computing any that are missing (each run is cached on its own)."""
    out = dict(proxy=lab.cached("hack_proxy", _proxy), runs={})
    for beta in BETAS:
        for s in SEEDS:
            out["runs"][f"{beta}_{s}"] = lab.cached(f"hack_{beta}_{s}", lambda: exp_hack_run(beta, s))
    return out


if __name__ == "__main__":
    args = sys.argv[1:] or ["bf16", "hack"]
    if "bf16" in args:
        lab.cached("bf16", exp_bf16)
    if "hack" in args:
        load_hack()
    if args[0] == "run":                    # python3 ch08_orglab.py run BETA SEED
        b, s = float(args[1]), int(args[2])
        lab.cached(f"hack_{b}_{s}", lambda: exp_hack_run(b, s))
