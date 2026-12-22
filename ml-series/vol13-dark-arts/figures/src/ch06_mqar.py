"""Ch 6: multi-query associative recall (MQAR) with four time-mixing layers.

One-layer models (mixer + MLP, pre-norm, residual) are trained on a recall
task: a context of N (key, value) pairs, each presented as one token, followed
by 16 queries that repeat stored keys; the model must output the paired value.
Mixers: softmax attention, linear attention, DeltaNet-style delta rule, and a
gated diagonal recurrence (vector state). The same model is trained on a mix
of N in {8,...,128} and evaluated at each N.  Seeds 0-2; LR picked per mixer
from {3e-3, 1e-2} on seed 0.  Results cached in figures/data/ch06_mqar.json.
"""
import os, sys, json, pathlib
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np

NK, NV, Q, D, DK = 128, 64, 16, 64, 32
NS = (8, 16, 32, 64, 128)
MIXERS = ("softmax", "delta", "linear", "rnn")
DATA = HERE.parents[1] / "data" / "ch06_mqar.json"


def make_batch(rng, B, N):
    keys = np.stack([rng.choice(NK, size=N, replace=False) for _ in range(B)])
    vals = rng.integers(0, NV, size=(B, N))
    qi = np.stack([rng.choice(N, size=Q, replace=N < Q) for _ in range(B)])
    qk = np.take_along_axis(keys, qi, 1); qv = np.take_along_axis(vals, qi, 1)
    k = np.concatenate([keys, qk], 1)
    v = np.concatenate([vals, np.full_like(qv, NV)], 1)     # value slot NV = "?" marker
    return k.astype(np.int32), v.astype(np.int32), qv.astype(np.int32)


def run_one(mixer, lr, seed, steps=1500, B=32):
    import jax, jax.numpy as jnp, optax

    def ln(x, eps=1e-5):
        mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / jnp.sqrt(var + eps)

    def l2n(x):
        return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)

    def init(key):
        ks = jax.random.split(key, 12)
        n = lambda k, s, std: std * jax.random.normal(k, s)
        p = dict(ek=n(ks[0], (NK, D), 1.0), ev=n(ks[1], (NV + 1, D), 1.0),
                 fc=n(ks[2], (D, 4 * D), D ** -0.5), fo=n(ks[3], (4 * D, D), (4 * D) ** -0.5),
                 out=n(ks[4], (D, NV), D ** -0.5))
        if mixer in ("softmax", "linear", "delta"):
            p.update(wq=n(ks[5], (D, DK), D ** -0.5), wk=n(ks[6], (D, DK), D ** -0.5),
                     wv=n(ks[7], (D, DK), D ** -0.5), wo=n(ks[8], (DK, D), DK ** -0.5))
        if mixer == "delta":
            p.update(wb=n(ks[9], (D,), D ** -0.5), bb=jnp.zeros(()))
        if mixer == "rnn":
            p.update(wx=n(ks[5], (D, D), D ** -0.5), wa=n(ks[6], (D, D), D ** -0.5), ba=2.0 * jnp.ones(D),
                     wg=n(ks[7], (D, D), D ** -0.5), wo=n(ks[8], (D, D), D ** -0.5))
        return p

    def mix(p, x):
        B_, T, _ = x.shape
        causal = jnp.tril(jnp.ones((T, T), bool))
        if mixer == "softmax":
            q, k, v = x @ p["wq"], x @ p["wk"], x @ p["wv"]
            a = jnp.where(causal, q @ k.transpose(0, 2, 1) / np.sqrt(DK), -1e9)
            return (jax.nn.softmax(a, -1) @ v) @ p["wo"]
        if mixer == "linear":            # S_t = S_{t-1} + v_t k_t^T ;  y_t = S_t q_t
            q, k, v = l2n(x @ p["wq"]), l2n(x @ p["wk"]), x @ p["wv"]
            a = jnp.where(causal, q @ k.transpose(0, 2, 1), 0.0)
            return (a @ v) @ p["wo"]
        if mixer == "delta":             # S_t = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T
            q, k, v = l2n(x @ p["wq"]), l2n(x @ p["wk"]), x @ p["wv"]
            beta = jax.nn.sigmoid(x @ p["wb"] + p["bb"])

            def stepf(S, inp):
                kt, vt, qt, bt = inp
                S = S + bt[:, None, None] * jnp.einsum("bi,bj->bij", vt - jnp.einsum("bij,bj->bi", S, kt), kt)
                return S, jnp.einsum("bij,bj->bi", S, qt)
            _, ys = jax.lax.scan(stepf, jnp.zeros((B_, DK, DK)),
                                 (k.transpose(1, 0, 2), v.transpose(1, 0, 2), q.transpose(1, 0, 2), beta.T))
            return ys.transpose(1, 0, 2) @ p["wo"]
        # gated diagonal recurrence: h_t = a_t * h_{t-1} + (1 - a_t) * u_t   (vector state, D numbers)
        u = x @ p["wx"]; a = jax.nn.sigmoid(x @ p["wa"] + p["ba"])

        def stepf(h, inp):
            h = inp[1] * h + (1 - inp[1]) * inp[0]
            return h, h
        _, hs = jax.lax.scan(stepf, jnp.zeros((B_, D)), (u.transpose(1, 0, 2), a.transpose(1, 0, 2)))
        return (hs.transpose(1, 0, 2) * jax.nn.sigmoid(x @ p["wg"])) @ p["wo"]

    def loss(p, k, v, y):
        x = p["ek"][k] + p["ev"][v]
        x = x + mix(p, ln(x))
        x = x + jax.nn.gelu(ln(x) @ p["fc"]) @ p["fo"]
        logits = (ln(x) @ p["out"])[:, -Q:]
        lp = jax.nn.log_softmax(logits, -1)
        return -jnp.take_along_axis(lp, y[..., None], -1).mean(), (logits.argmax(-1) == y).mean()

    rng = np.random.default_rng(seed)
    p = init(jax.random.PRNGKey(seed))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, 50, steps, lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    st = opt.init(p)

    @jax.jit
    def upd(p, st, k, v, y):
        (l, a), g = jax.value_and_grad(loss, has_aux=True)(p, k, v, y)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    ev = jax.jit(loss)
    for s in range(steps):
        p, st, l = upd(p, st, *make_batch(rng, B, NS[s % len(NS)]))
    erng = np.random.default_rng(999)
    acc = {str(N): float(np.mean([ev(p, *make_batch(erng, 256, N))[1] for _ in range(4)])) for N in NS}
    return dict(mixer=mixer, lr=lr, seed=seed, acc=acc, final_train_loss=float(l))


def plot():
    import lmstyle as lm
    lm.setup(accent="9A6B12")
    res = json.loads(DATA.read_text())
    fig, ax = lm.figure(3.9, aspect=0.7)
    style = {"softmax": (lm.ACCENT, "softmax attention\n(KV cache grows with N)"),
             "delta": (lm.GREEN, "delta rule\n(32×32 matrix state)"),
             "linear": (lm.BLUE, "linear attention\n(32×32 matrix state)"),
             "rnn": (lm.CORAL, "gated RNN\n(64-number vector state)")}
    for m in MIXERS:
        runs = [r for r in res["final"] if r["mixer"] == m]
        A = np.array([[r["acc"][str(N)] for N in NS] for r in runs])
        c, lab = style[m]
        for row in A:
            ax.plot(NS, row, color=c, lw=0.8, alpha=0.35)
        ax.plot(NS, A.mean(0), color=c, lw=2, marker="o", ms=3.5)
        ypos = {"softmax": 1.0, "linear": 0.79, "delta": 0.58, "rnn": 0.03}[m]
        ax.text(NS[-1] * 1.12, ypos, lab, color=c, fontsize=7.5, va="center")
    ax.axhline(1 / NV, color=lm.GRAY, lw=0.8, ls=":")
    ax.text(8, 1 / NV + 0.03, "chance (1/64)", color=lm.GRAY, fontsize=7.5)
    ax.axvline(DK, color=lm.GRAY, lw=0.7, ls="--")
    ax.text(DK * 1.05, 0.55, "$N = d_k = 32$", color=lm.GRAY, fontsize=7.5)
    ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlim(7, 135); ax.set_ylim(0, 1.04)
    ax.set_xlabel("key–value pairs in the context, $N$")
    ax.set_ylabel("recall accuracy")
    lm.save(fig, __file__, "ch06_mqar")


if __name__ == "__main__":
    if not DATA.exists():   # serial fallback (slow); normally produced by a parallel runner
        sweep = [run_one(m, lr, 0) for m in MIXERS for lr in (3e-3, 1e-2)]
        best = {m: min((r for r in sweep if r["mixer"] == m), key=lambda r: r["final_train_loss"])["lr"] for m in MIXERS}
        final = [r for r in sweep if r["lr"] == best[r["mixer"]]]
        final += [run_one(m, best[m], s) for m in MIXERS for s in (1, 2)]
        DATA.write_text(json.dumps(dict(sweep=sweep, best_lr=best, final=final)))
    plot()
