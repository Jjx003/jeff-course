"""Ch 4: sharpness-aware minimisation when data is scarce.

Experiment (cached in figures/data/ch04_sam.json): the character MLP
(context 6, two hidden layers of width 256) trained on only 20,000 training
windows (so it overfits) with Adam (lr 2e-3, batch 128, 2500 steps, about
16 epochs), with SAM radius rho in {0, 0.05, 0.1, 0.2}; three seeds each.
SAM takes the gradient at w + rho g/||g|| instead of at w. We record final
train and validation loss and the top Hessian eigenvalue of the training loss
on 4096 training windows (power iteration on Hessian-vector products).
Figure: ch04_sam.pdf.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_charmlp import *  # noqa: F401,F403
import lmstyle as lm

C, W, NTRAIN, STEPS = 6, 256, 20000, 2500
RHOS = [0.0, 0.05, 0.1, 0.2]


def experiment():
    Xtr, Ytr = windows(C, NTRAIN, "train", seed=11)
    Xv, Yv = windows(C, 20000, "val", seed=1)
    Xh, Yh = Xtr[:4096], Ytr[:4096]
    L = jax.jit(xent)

    @jax.jit
    def hvp(p, v):
        return jax.jvp(jax.grad(lambda q: xent(q, Xh, Yh)), (p,), (v,))[1]

    def lam(p, it=30):
        v = tmap(lambda x: jnp.ones_like(x), p)
        for _ in range(it):
            hv = hvp(p, v); n = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(hv)))
            v = tmap(lambda x: x / n, hv)
        return float(sum(jnp.sum(a * b) for a, b in zip(jax.tree_util.tree_leaves(v), jax.tree_util.tree_leaves(hvp(p, v)))))
    out = []
    for rho in RHOS:
        for seed in range(3):
            t0 = time.time()
            rng = np.random.default_rng(500 + seed)

            def sample(t):
                ix = rng.integers(0, NTRAIN, size=128)
                return Xtr[ix], Ytr[ix]
            p = adam_train(init_relu(jax.random.PRNGKey(seed), C, W), sample, STEPS, 2e-3, sam_rho=rho)
            row = {"rho": rho, "seed": seed, "train": float(L(p, Xtr, Ytr)), "val": float(L(p, Xv, Yv)), "lam": lam(p)}
            out.append(row)
            print(row, f"{time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    data = org.cached("ch04_sam", experiment)
    lm.setup(accent="9A6B12")
    fig, (a1, a2) = lm.figure("wide", aspect=0.32, ncols=2, gridspec_kw={"wspace": 0.3})
    for r in data:
        a1.plot(r["lam"], r["val"], "o", color=lm.ACCENT if r["rho"] else lm.GRAY, ms=4 + 18 * r["rho"], alpha=0.8, mec="white", mew=0.5)
    rhos = sorted({r["rho"] for r in data})
    for rho in rhos:
        rs = [r for r in data if r["rho"] == rho]
        lx = np.mean([r["lam"] for r in rs]); ly = np.mean([r["val"] for r in rs])
        a1.annotate(rf"$\rho={rho:g}$", (lx, ly), xytext=(6, 4), textcoords="offset points", fontsize=7.5)
    a1.set_xlim(1, 5.8)
    a1.set_xlabel(r"sharpness $\lambda_{\max}$ of the training loss")
    a1.set_ylabel("validation loss")
    a1.set_title("(a) each dot is one run", loc="left")
    for key, c, lab in [("train", lm.BLUE, "train"), ("val", lm.ACCENT, "validation")]:
        m = [np.mean([r[key] for r in data if r["rho"] == rho]) for rho in rhos]
        sd = [np.std([r[key] for r in data if r["rho"] == rho]) for rho in rhos]
        a2.errorbar(rhos, m, yerr=sd, color=c, marker="o", ms=3.5, lw=1.4, capsize=2)
        a2.text(rhos[-1] + 0.006, m[-1], lab, color=c, fontsize=7.5, va="center")
    a2.set_xlabel(r"SAM radius $\rho$"); a2.set_ylabel("final loss (mean $\\pm$ sd, 3 seeds)")
    a2.set_xlim(-0.01, 0.25)
    a2.set_title("(b) train and validation loss", loc="left")
    lm.save(fig, __file__, "ch04_sam")
