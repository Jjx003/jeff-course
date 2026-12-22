"""Ch 4: full-batch gradient descent on the organism: does it find the edge?

Experiment (cached in figures/data/ch04_eos_organism.json): plain gradient
descent (optimizer="sgd", no clipping, no weight decay, constant LR, no
warmup) on one fixed batch of 16 training sequences of 64 characters, at
eta in {0.05, 0.1, 0.2}. Every 20 steps we estimate the largest (and smallest)
Hessian eigenvalue of the full-batch loss with 15 Lanczos iterations.
Figure: ch04_eos_organism.pdf.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import *  # noqa: F401,F403
import lmstyle as lm

ETAS = [0.05, 0.1, 0.2]
STEPS = 300


def run(eta):
    cfg = org.Config(optimizer="sgd", grad_clip=0.0, weight_decay=0.0, seed=0)
    tr, _ = org.corpus()
    rng = np.random.default_rng(7)
    N, T = 16, 64
    ix = rng.integers(0, len(tr) - T - 1, size=N)
    X = np.stack([tr[i:i + T] for i in ix]).astype(np.int32)
    Y = np.stack([tr[i + 1:i + T + 1] for i in ix]).astype(np.int32)
    step = org.make_step(cfg)
    hvp = hvp_fn(cfg, X, Y)
    p = org.init_params(cfg, jax.random.PRNGKey(0))
    opt = org.init_opt(p)
    out = {"step": [], "loss": [], "lam_step": [], "lam": [], "lmin": []}
    t0 = time.time()
    for s in range(STEPS + 1):
        if s % 20 == 0:
            lo, hi = lanczos_extremes(hvp, p, iters=15, key=s)
            out["lam_step"].append(s); out["lam"].append(hi); out["lmin"].append(lo)
            print(eta, s, out["loss"][-1] if out["loss"] else None, hi, f"{time.time()-t0:.0f}s", flush=True)
        if s == STEPS:
            break
        p, opt, loss, nll, *_ = step(p, opt, X, Y, eta)
        out["step"].append(s); out["loss"].append(float(nll))
    return out


def experiment():
    return {str(e): run(e) for e in ETAS}


if __name__ == "__main__":
    data = org.cached("ch04_eos_organism", experiment)
    lm.setup(accent="9A6B12")
    fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw={"wspace": 0.28})
    cols = {0.05: lm.BLUE, 0.1: lm.ACCENT, 0.2: lm.CORAL}
    for e in ETAS:
        d = data[str(e)]
        a1.plot(d["step"], d["loss"], color=cols[e], lw=1.1)
        a2.plot(d["lam_step"], d["lam"], "-o", ms=2.5, color=cols[e], lw=1.3)
        a2.axhline(2 / e, color=cols[e], lw=0.8, ls=":")
    for e, (x, y) in {0.05: (150, 2.25), 0.1: (200, 0.5), 0.2: (110, 3.2)}.items():
        a1.text(x, y, rf"$\eta={e}$", color=cols[e], fontsize=7.5)
    for e in ETAS:
        a2.text(308, data[str(e)]["lam"][-1] + (6 if e == 0.1 else 0), rf"$\eta={e}$", color=cols[e], fontsize=7.5, va="center")
    a2.set_xlim(-8, 350)
    a1.set_xlabel("step"); a1.set_ylabel("training loss (full batch)")
    a1.set_title("(a) loss", loc="left")
    a2.set_xlabel("step"); a2.set_ylabel(r"sharpness $\lambda_{\max}$")
    a2.set_title(r"(b) sharpness; dotted lines at $2/\eta$", loc="left")
    lm.save(fig, __file__, "ch04_eos_organism")
