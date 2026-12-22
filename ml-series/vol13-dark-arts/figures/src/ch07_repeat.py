"""Ch07: repeated data on the organism at fixed compute.

Every run reads the same 600 steps x 32 x 64 = 1.23M characters. Pools: the full
training corpus ('F0', ~0.3 epochs) and pools of U = 307,200 / 76,800 / 19,200 /
2,400 characters (4 / 16 / 64 / 512 epochs). A pool is U/300 randomly chosen
300-character passages from across the whole corpus (fixed across seeds), placed
at the front of the corpus so that Config(train_tokens=U) selects exactly it; the
organism file itself is not modified. Arms 'D19k_wd1', 'D19k_wd3' vary weight
decay on the 64-epoch pool; 'U19k' is the *contiguous* first 19,200 characters
(the confounded version, discussed in the text). Three seeds each; ensembles
average the seeds' predicted probabilities.

  python3 ch07_repeat.py --run TAG U WD   # one arm (~1 min per seed on an idle CPU)
  python3 ch07_repeat.py                  # plot from figures/data/ch07_repeat.json
Produces ch07_repeat.pdf and ch07_remedies.pdf.
"""
import sys, pathlib, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
CACHE = DATA / "ch07_repeat.json"
READ = 600 * 32 * 64


def run_arm(tag, U, wd, contiguous=False):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "lab"))
    import organism as org
    import jax, jax.numpy as jnp
    if U and not contiguous:
        orig = org.corpus

        def diverse():
            tr, va = orig()
            rng = np.random.default_rng(2024)
            slots = np.sort(rng.choice(len(tr) // 300, U // 300, replace=False))
            pool = np.concatenate([tr[s * 300:(s + 1) * 300] for s in slots])
            return np.concatenate([pool, tr]), va
        org.corpus = diverse
    base = org.Config(steps=600, train_tokens=U, weight_decay=wd)
    rng = np.random.default_rng(777); it = org.batches(base, "val", rng, B=64)
    VB = [next(it) for _ in range(16)]
    rng = np.random.default_rng(778); it = org.batches(base, "train", rng, B=64)
    TB = [next(it) for _ in range(8)]
    fwd = jax.jit(lambda p, x: jax.nn.log_softmax(org.forward(base, p, x), -1))

    def nll(lps, batches):
        return float(np.mean([-np.take_along_axis(lp, y[..., None], -1)[..., 0].mean()
                              for (x, y), lp in zip(batches, lps)]))
    res = {"U": U, "wd": wd, "pool": "contiguous" if contiguous else "diverse", "runs": []}
    lps = []
    for s in (0, 1, 2):
        log, p = org.train(base.replace(seed=s), return_params=True)
        lv = [np.asarray(fwd(p, jnp.asarray(x))) for x, _ in VB]
        lt = [np.asarray(fwd(p, jnp.asarray(x))) for x, _ in TB]
        lps.append(lv)
        res["runs"].append({"seed": s, "eval_step": log["eval_step"], "val_loss": log["val_loss"],
                            "val16": nll(lv, VB), "train16": nll(lt, TB)})
    for k in (2, 3):
        ens = [np.log(np.mean([np.exp(l[i]) for l in lps[:k]], 0)) for i in range(len(VB))]
        res[f"ens{k}_val"] = nll(ens, VB)
    D = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    D[tag] = res
    CACHE.write_text(json.dumps(D))


if len(sys.argv) > 1 and sys.argv[1] == "--run":
    run_arm(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), contiguous=sys.argv[2].startswith("U"))
    sys.exit(0)

D = json.loads(CACHE.read_text())
ARMS = [("F0", None), ("D307k", 307200), ("D77k", 76800), ("D19k", 19200), ("D2k", 2400)]
ARMS = [(t, u) for t, u in ARMS if t in D]


def ep(u):
    return READ / u if u else READ / 3832823


def stats(tag, key="val16"):
    v = np.array([r[key] for r in D[tag]["runs"]])
    return v.mean(), v.std(), v


for tag in D:
    m, s, v = stats(tag)
    print(f"{tag:10s} U={D[tag]['U']:7d} wd={D[tag]['wd']} ep={ep(D[tag]['U']):7.2f} val={m:.3f}+-{s:.3f} "
          f"{np.round(v, 3)} train={stats(tag, 'train16')[0]:.3f} ens2={D[tag].get('ens2_val', 0):.3f} "
          f"ens3={D[tag].get('ens3_val', 0):.3f}")

# ---- Figure: repetition -------------------------------------------------------
fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2)
E = np.array([ep(u) for _, u in ARMS])
for key, col, lab in (("val16", lm.ACCENT, "held-out text"), ("train16", lm.BLUE, "the training pool")):
    M = np.array([stats(t, key)[0] for t, _ in ARMS])
    for e, (t, _) in zip(E, ARMS):
        ax.plot([e] * len(stats(t, key)[2]), stats(t, key)[2], "o", mfc="none", mec=col, ms=3.5, mew=0.8)
    ax.plot(E, M, color=col, lw=1.6, label=lab)
ax.axhline(np.log(48), color=lm.GRAY, lw=0.8, ls=":")
ax.text(E[1], np.log(48) + 0.12, "uniform guessing", color=lm.GRAY, fontsize=7)
ax.set_xscale("log", base=2)
ax.set_xticks(E)
ax.set_xticklabels(["0.3"] + [f"{e:.0f}" for e in E[1:]])
ax.set_xlabel("epochs over the pool (same compute)")
ax.set_ylabel("loss (nats/char)")
ax.set_ylim(0, 6.6)
ax.legend(loc="upper left", fontsize=7.5)
ax.set_title("(a) final loss", loc="left")
cols = [lm.INK, lm.GREEN, lm.PURPLE, lm.ACCENT, lm.CORAL]
YTOP = 3.0
cluster = []
for (t, u), c, e in zip(ARMS, cols, E):
    steps = np.array(D[t]["runs"][0]["eval_step"])
    v = np.mean([r["val_loss"] for r in D[t]["runs"]], 0)
    lab = ("0.3" if u is None else f"{e:.0f}") + " epochs"
    bx.plot(steps, v, color=c, lw=1.5)
    if u is None or u > 19200:
        cluster.append(v[-1])
    elif v[-1] < YTOP:
        bx.text(steps[-1] + 12, v[-1], lab, color=c, fontsize=7, va="center")
    else:
        i = int(np.argmax(v > YTOP))
        bx.text(steps[i] + 15, YTOP - 0.04, f"{lab} (ends at {v[-1]:.1f})", color=c, fontsize=7, va="top")
bx.set_xlim(0, 720)
bx.text(600, np.mean(cluster) - 0.05, "0.3, 4 and 16 epochs", color=lm.INK, fontsize=7, va="top", ha="right")
bx.set_ylim(2.05, YTOP)
bx.set_xlabel("training step")
bx.set_ylabel("validation loss")
bx.set_title("(b) validation loss during training", loc="left")
fig.tight_layout(w_pad=1.6)
lm.save(fig, __file__, "ch07_repeat")

# ---- Figure: remedies ---------------------------------------------------------
fig, (ax, bx) = lm.figure("wide", aspect=0.34, ncols=2)
wds = [(0.1, "D19k"), (1.0, "D19k_wd1"), (3.0, "D19k_wd3")]
wds = [(w, t) for w, t in wds if t in D]
for key, col, lab in (("val16", lm.ACCENT, "held-out text"), ("train16", lm.BLUE, "training pool")):
    M = [stats(t, key)[0] for _, t in wds]
    S = [stats(t, key)[1] for _, t in wds]
    ax.errorbar([w for w, _ in wds], M, yerr=S, color=col, lw=1.6, marker="o", ms=4, capsize=2, label=lab)
if "F0" in D:
    ax.axhline(stats("F0")[0], color=lm.GRAY, lw=0.9, ls="--")
    ax.text(0.1, stats("F0")[0] - 0.03, "fresh data, no repeats", color=lm.GRAY, fontsize=7, va="top")
ax.set_xscale("log")
ax.set_xticks([0.1, 1, 3])
ax.set_xticklabels(["0.1\n(default)", "1", "3"])
ax.set_xlabel("weight decay (64 epochs)")
ax.set_ylabel("loss (nats/char)")
ax.set_ylim(1.98, 2.5)
ax.legend(loc="upper left", fontsize=7.5, ncol=2)
ax.set_title("(a) more weight decay", loc="left")
ens_arms = [(t, u) for t, u in ARMS if u is None or u >= 19200]
E2 = np.array([ep(u) for _, u in ens_arms])
for k, col, lab in ((1, lm.GRAY, "one model"), (2, lm.PURPLE, "ensemble of 2"), (3, lm.ACCENT, "ensemble of 3")):
    y = [stats(t)[0] if k == 1 else D[t].get(f"ens{k}_val", np.nan) for t, _ in ens_arms]
    bx.plot(E2, y, color=col, lw=1.6, marker="o", ms=3.5, label=lab)
bx.set_xscale("log", base=2)
bx.set_xticks(E2)
bx.set_xticklabels(["0.3"] + [f"{e:.0f}" for e in E2[1:]])
bx.set_xlabel("epochs over the pool")
bx.set_ylabel("validation loss")
bx.legend(loc="upper left", fontsize=7.5)
bx.set_title("(b) averaging independent runs", loc="left")
fig.tight_layout(w_pad=1.6)
lm.save(fig, __file__, "ch07_remedies")
