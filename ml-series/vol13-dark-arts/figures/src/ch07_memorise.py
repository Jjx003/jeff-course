"""Ch07: extractable memorisation in the organism.

For pools of U characters (the first U characters of the corpus; 600 steps, seed 0),
prompt with 256 random 32-character passages from the pool (and, as a control,
from unseen validation text), greedy-decode 32 characters, and record whether the
continuation is reproduced exactly and how many leading characters are right.
Run with --run U1 U2 ... to regenerate; results cached in figures/data/ch07_memorise.json.
"""
import sys, pathlib, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")
CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "ch07_memorise.json"
PRE, CONT, NP = 32, 32, 256


def run(Us):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "lab"))
    import organism as org
    import jax, jax.numpy as jnp
    train_ids, val_ids = org.corpus()
    res = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    for U in Us:
        cfg = org.Config(steps=600, train_tokens=U, seed=0)
        log, p = org.train(cfg, return_params=True)
        fwd = jax.jit(lambda p, x: org.forward(cfg, p, x)[:, -1])

        def greedy(prompts):
            x = np.array(prompts, np.int32)
            for _ in range(CONT):
                nxt = np.asarray(fwd(p, jnp.asarray(x[:, -cfg.seq_len:]))).argmax(-1)[:, None]
                x = np.concatenate([x, nxt.astype(np.int32)], 1)
            return x[:, PRE:]
        rng = np.random.default_rng(5)
        out = {}
        for name, ids in (("pool", train_ids[:U]), ("val", val_ids)):
            pos = rng.integers(0, len(ids) - PRE - CONT, NP)
            prompts = [ids[i:i + PRE] for i in pos]
            truth = np.array([ids[i + PRE:i + PRE + CONT] for i in pos])
            match = greedy(prompts) == truth
            first_wrong = np.where(match.all(1), CONT, np.argmin(match, 1))
            out[name] = {"exact": float(match.all(1).mean()), "mean_prefix": float(first_wrong.mean())}
        out["final_val"] = log["final_val"]
        res[str(U)] = out
        CACHE.write_text(json.dumps(res))


if len(sys.argv) > 1 and sys.argv[1] == "--run":
    run([int(u) for u in sys.argv[2:]])
    sys.exit(0)

D = json.loads(CACHE.read_text())
Us = sorted(int(u) for u in D)
READ = 600 * 32 * 64
ep = np.array([READ / u for u in Us])
ex = np.array([D[str(u)]["pool"]["exact"] for u in Us])
mp = np.array([D[str(u)]["pool"]["mean_prefix"] for u in Us])
mv = np.array([D[str(u)]["val"]["mean_prefix"] for u in Us])
for u, e, a, b, v in zip(Us, ex, mp, mv, [D[str(u)]["final_val"] for u in Us]):
    print(u, READ / u, e, a, b, v)

fig, (ax, bx) = lm.figure("wide", aspect=0.34, ncols=2)
ax.plot(ep, 100 * ex, color=lm.ACCENT, lw=1.8, marker="o", ms=4)
ax.set_xscale("log", base=2)
ax.set_xticks(ep)
ax.set_xticklabels([f"{e:.0f}" for e in ep])
ax.set_ylim(-4, 100)
ax.set_xlabel("epochs over the pool")
ax.set_ylabel("exact 32-char continuations (%)")
ax.set_title("(a) verbatim recall: a cliff", loc="left")
bx.plot(ep, mp, color=lm.ACCENT, lw=1.8, marker="o", ms=4)
bx.plot(ep, mv, color=lm.GRAY, lw=1.4, marker="o", ms=3, ls="--")
bx.set_xscale("log", base=2)
bx.set_yscale("log")
bx.set_xticks(ep)
bx.set_xticklabels([f"{e:.0f}" for e in ep])
bx.set_yticks([0.3, 1, 3, 10, 30])
bx.set_yticklabels(["0.3", "1", "3", "10", "30"])
from matplotlib.ticker import NullFormatter
bx.yaxis.set_minor_formatter(NullFormatter())
bx.set_xlabel("epochs over the pool")
bx.set_ylabel("correct characters before\nthe first mistake (mean)")
bx.set_ylim(0.15, 45)
bx.text(45, 1.55, "prompts from the pool", color=lm.ACCENT, fontsize=7.5, ha="center")
bx.text(45, 0.24, "prompts from unseen text", color=lm.GRAY, fontsize=7.5, ha="center")
bx.set_title("(b) the same runs, a gentler measure", loc="left")
fig.tight_layout(w_pad=1.8)
lm.save(fig, __file__, "ch07_memorise")
