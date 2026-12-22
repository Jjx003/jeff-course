"""Ch 6: the softmax bottleneck, measured on character bigrams.

From the organism's training text we count bigrams C[a, c] (49 x 49). The
best possible next-character model that sees only the previous character has
cross-entropy H(next | prev) (the conditional entropy). We then fit models whose
logit table is restricted to rank r:
   softmax:  log p(c | a) = log softmax( U_a . W_c + b_c )      (U, W have r columns)
   MoS-4:    p(c | a) = sum_j pi_j(a) softmax( U^(j)_a . W_c + b^(j)_c ),  4 rank-r components
by full-batch Adam on the exact bigram cross-entropy (JAX). Seed 0.
Cached in figures/data/ch06_bigram.json.
"""
import os, sys, json, pathlib
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
sys.path.insert(0, str(HERE.parents[2] / "lab"))
import numpy as np

DATA = HERE.parents[1] / "data" / "ch06_bigram.json"
RANKS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
SHOW = " abcdefghijklmnopqrstuvwxyz"


def experiment(steps=4000):
    import jax, jax.numpy as jnp, optax
    import organism as org
    tr, _ = org.corpus(); V = org.VOCAB
    C = np.zeros((V, V)); np.add.at(C, (tr[:-1], tr[1:]), 1)
    Pemp = C / C.sum(1, keepdims=True).clip(1)
    H = float(-(C * np.log(np.where(C > 0, Pemp, 1))).sum() / C.sum())
    Cj = jnp.array(C / C.sum())
    idx = [org.ALPHABET.index(ch) for ch in SHOW]

    def fit(r, K):
        ks = jax.random.split(jax.random.PRNGKey(0), 2)
        p = dict(U=0.1 * jax.random.normal(ks[0], (K, V, r)), W=0.1 * jax.random.normal(ks[1], (V, r)),
                 b=jnp.zeros((K, V)), pi=jnp.zeros((V, K)))

        def logP(p):
            lp = jax.nn.log_softmax(jnp.einsum("kar,cr->kac", p["U"], p["W"]) + p["b"][:, None, :], -1)
            return jax.scipy.special.logsumexp(lp + jax.nn.log_softmax(p["pi"], -1).T[:, :, None], axis=0)
        opt = optax.adam(optax.cosine_decay_schedule(0.05, steps, 0.01)); st = opt.init(p)

        def body(c, _):
            p, st = c
            l, g = jax.value_and_grad(lambda q: -(Cj * logP(q)).sum())(p)
            u, st = opt.update(g, st, p)
            return (optax.apply_updates(p, u), st), l
        (p, _), ls = jax.jit(lambda p, st: jax.lax.scan(body, (p, st), None, length=steps))(p, st)
        lp = np.array(logP(p))
        return float(-(C / C.sum() * lp).sum()), np.exp(lp)[np.ix_(idx, idx)]

    out = dict(H=H, ranks=RANKS, softmax=[], mos=[], tables={})
    out["tables"]["true"] = Pemp[np.ix_(idx, idx)].tolist()
    for r in RANKS:
        l1, P1 = fit(r, 1); l4, P4 = fit(r, 4)
        out["softmax"].append(l1); out["mos"].append(l4)
        if r in (2, 4):
            out["tables"][f"softmax{r}"] = P1.tolist()
        if r == 2:
            out["tables"]["mos2"] = P4.tolist()
        print(r, l1, l4, flush=True)
    return out


def plot():
    import lmstyle as lm
    lm.setup(accent="9A6B12")
    res = json.loads(DATA.read_text())
    fig = lm.plt.figure(figsize=(6.4, 3.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.55, 1, 1, 0.05], wspace=0.3, hspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    r = np.array(res["ranks"]); H = res["H"]
    ax.plot(r, np.array(res["softmax"]) - H, color=lm.ACCENT, marker="o", ms=3)
    ax.plot(r, np.array(res["mos"]) - H, color=lm.GREEN, marker="s", ms=3)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 48]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "48"])
    ax.set_xlabel("rank $r$ of the logit table")
    ax.set_ylabel("excess loss over $H(\\mathrm{next}\\mid\\mathrm{prev})$ (nats)")
    ax.text(2.2, (res["softmax"][1] - H) * 1.25, "softmax, rank $r$", color=lm.ACCENT, fontsize=7.5)
    lm.annotate(ax, "mixture of 4\nsoftmaxes,\nrank $r$ each", (3.0, 0.006), (1.05, 2e-4), color=lm.GREEN)
    ax.set_ylim(1e-5, 1); ax.axhline(0.01, color=lm.GRAY, lw=0.6, ls=":")
    ax.text(20, 0.012, "0.01 nats", color=lm.GRAY, fontsize=7)
    tabs = [("true", "(b) measured bigrams"), ("softmax2", "(c) softmax, rank 2"),
            ("softmax4", "(d) softmax, rank 4"), ("mos2", "(e) MoS-4, rank 2")]
    cm = lm.cmap()
    for i, (k, title) in enumerate(tabs):
        a = fig.add_subplot(gs[i // 2, 1 + i % 2])
        im = a.imshow(np.sqrt(np.array(res["tables"][k])), cmap=cm, vmin=0, vmax=np.sqrt(0.6), aspect="equal")
        a.set_title(title, fontsize=7.5, loc="left")
        a.set_xticks([0, 8, 21]); a.set_xticklabels(["sp", "h", "u"], fontsize=7)
        a.set_yticks([0, 17, 20]); a.set_yticklabels(["sp", "q", "t"], fontsize=7)
        a.tick_params(length=0)
    cax = fig.add_subplot(gs[:, 3])
    cb = fig.colorbar(im, cax=cax); cb.set_ticks(np.sqrt([0.01, 0.1, 0.3, 0.6])); cb.set_ticklabels(["0.01", "0.1", "0.3", "0.6"])
    cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
    cb.set_label("$p(\\mathrm{next}\\mid\\mathrm{prev})$", fontsize=7.5)
    ax.set_title("(a) how much does the rank limit cost?", fontsize=8, loc="left")
    lm.save(fig, __file__, "ch06_bigram")


if __name__ == "__main__":
    if not DATA.exists():
        DATA.write_text(json.dumps(experiment()))
    plot()
