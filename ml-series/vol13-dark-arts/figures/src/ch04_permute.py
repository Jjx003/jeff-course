"""Ch 4: permutation symmetry and re-basin on a character-level MLP.

Experiment (cached in figures/data/ch04_permute.json): two-hidden-layer ReLU
MLPs (context 6 characters, widths 32/128/512) trained with Adam (lr 2e-3,
batch 256, 3000 steps) from two different seeds (init and data order). We
evaluate validation loss along the straight line between them (a) as is,
(b) after permuting the second network's hidden units to match the first by
weight matching (alternating Hungarian assignments, as in Git Re-Basin), and
(c) by activation matching (correlations of hidden activations on 4096
training windows).
Figure: ch04_permute.pdf.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_charmlp import *  # noqa: F401,F403
from scipy.optimize import linear_sum_assignment
import lmstyle as lm

C = 6
WIDTHS = [32, 128, 512]
ALPHA = np.linspace(0, 1, 11)


def permute(p, P1, P2):
    q = dict(p)
    q["W1"] = p["W1"][:, P1]; q["b1"] = p["b1"][P1]
    q["W2"] = p["W2"][P1][:, P2]; q["b2"] = p["b2"][P2]
    q["W3"] = p["W3"][P2]
    return q


def weight_match(a, b, iters=30):
    A = {k: np.array(x) for k, x in a.items()}; B = {k: np.array(x) for k, x in b.items()}
    w = A["b1"].shape[0]; P1 = np.arange(w); P2 = np.arange(w)
    for _ in range(iters):
        S = A["W1"].T @ B["W1"] + np.outer(A["b1"], B["b1"]) + A["W2"] @ B["W2"][:, P2].T
        P1 = linear_sum_assignment(-S)[1]
        S = A["W2"].T @ B["W2"][P1] + np.outer(A["b2"], B["b2"]) + A["W3"] @ B["W3"].T
        P2 = linear_sum_assignment(-S)[1]
    return permute(b, P1, P2)


def act_match(a, b, X):
    ha = [np.array(h) for h in hidden(a, X)]
    hb = [np.array(h) for h in hidden(b, X)]
    Ps = []
    for x, y in zip(ha, hb):
        x = (x - x.mean(0)) / (x.std(0) + 1e-6); y = (y - y.mean(0)) / (y.std(0) + 1e-6)
        Ps.append(linear_sum_assignment(-(x.T @ y))[1])
    return permute(b, *Ps)


def experiment():
    Xv, Yv = windows(C, 20000, "val", seed=1)
    Xm, _ = windows(C, 4096, "train", seed=2)
    L = jax.jit(xent)
    out = {}
    for w in WIDTHS:
        t0 = time.time()
        nets = []
        for s in (0, 1):
            rng = np.random.default_rng(100 + s)
            sample = lambda t, rng=rng: windows(C, 256, "train", seed=int(rng.integers(1 << 30)))
            nets.append(adam_train(init_relu(jax.random.PRNGKey(s), C, w), sample, 3000, 2e-3))
        a, b = nets
        res = {}
        for name, bb in [("naive", b), ("weight", weight_match(a, b)), ("act", act_match(a, b, Xm))]:
            res[name] = [float(L(lerp(a, bb, t), Xv, Yv)) for t in ALPHA]
        out[str(w)] = res
        print(w, {k: (round(v[0], 3), round(v[5], 3), round(v[-1], 3)) for k, v in res.items()}, f"{time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    data = org.cached("ch04_permute", experiment)
    lm.setup(accent="9A6B12")
    fig, axes = lm.figure("wide", aspect=0.30, ncols=3, sharey=True)
    sty = {"naive": (lm.GRAY, "-", "as trained"), "weight": (lm.BLUE, "-", "weight matching"),
           "act": (lm.ACCENT, "-", "activation matching")}
    for ax, w in zip(axes, WIDTHS):
        for k, (c, ls, lab) in sty.items():
            ax.plot(ALPHA, data[str(w)][k], ls, color=c, lw=1.5, label=lab)
        ax.set_title(f"width {w}", loc="left")
        ax.set_xlabel(r"$\alpha$")
    axes[0].set_ylabel("validation loss")
    axes[1].legend(loc="lower center", fontsize=7.5, ncol=1, handlelength=1.6)
    axes[0].set_ylim(0.95, 3.5)
    lm.save(fig, __file__, "ch04_permute")
