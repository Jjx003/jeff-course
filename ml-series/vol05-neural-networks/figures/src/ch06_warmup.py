"""Chapter 6: why Adam wants a warmup.
Train the 3-hidden-layer spiral MLP (width 64, He init, minibatches of 64)
with Adam (beta1 = 0.9, beta2 = 0.999). At every step record, over all
parameters (excluding those with exactly zero gradient so far, i.e. inputs to
dead units), the ratio |m_hat / (sqrt(v_hat) + eps)|: the step in units of eta.
(a) median and 10th-90th percentile of that ratio over the first 1,000 steps.
(b) the median step actually taken, eta_k * ratio, with a constant learning
    rate 1e-3 and with a 200-step linear warmup to the same peak."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch06_common import spirals, init_mlp, loss_and_grads

lm.setup(accent="283593")
S = [2, 64, 64, 64, 3]
X, y = spirals()
K, ETA, WARM = 1000, 1e-3, 200
b1, b2, eps = 0.9, 0.999, 1e-8


def run(warm):
    P = init_mlp(S, seed=0)
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    rng = np.random.default_rng(0)
    seen = None
    med, lo, hi, step_med = [], [], [], []
    for k in range(1, K + 1):
        idx = rng.choice(len(y), 64, replace=False)
        _, G = loss_and_grads(P, X[idx], y[idx])
        lr = ETA * min(1.0, k / warm) if warm else ETA
        ratios = []
        for i, (p, g) in enumerate(zip(P, G)):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            r = (m[i] / (1 - b1 ** k)) / (np.sqrt(v[i] / (1 - b2 ** k)) + eps)
            p -= lr * r
            ratios.append(np.abs(r).ravel())
        allg = np.concatenate([np.abs(g).ravel() for g in G])
        seen = allg > 0 if seen is None else (seen | (allg > 0))
        rr = np.concatenate(ratios)[seen]
        q = np.percentile(rr, [10, 50, 90])
        lo.append(q[0]); med.append(q[1]); hi.append(q[2]); step_med.append(lr * q[1])
    return [np.array(a) for a in (med, lo, hi, step_med)]


med, lo, hi, st_const = run(0)
_, _, _, st_warm = run(WARM)
print("median ratio at k=1,10,100,1000:", med[0], med[9], med[99], med[-1])
print("10th pct at k=1:", lo[0], " 90th at k=1:", hi[0])
k = np.arange(1, K + 1)
fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw=dict(wspace=0.28))
a1.fill_between(k, lo, hi, color=lm.ACCENT, alpha=0.15, lw=0)
a1.plot(k, med, color=lm.ACCENT, lw=1.6)
a1.set_xscale("log"); a1.set_xlim(1, K); a1.set_ylim(0, 1.08)
a1.set_xlabel("step $k$"); a1.set_ylabel("$|\\hat m / \\sqrt{\\hat v}\\,|$  (step in units of $\\eta$)")
a1.set_title("(a) how big a step Adam asks for", loc="left")
lm.annotate(a1, "step 1: every parameter\nmoves exactly $\\eta$", xy=(1.08, 1.0), xytext=(14, 0.9), color=lm.INK)
lm.annotate(a1, "median", xy=(300, med[299]), xytext=(150, 0.55), color=lm.ACCENT)
a1.text(1.2, 0.04, "band: middle 80%\nof parameters", fontsize=7, color=lm.ACCENT)

a2.plot(k, st_const / ETA, color=lm.GRAY, lw=1.3)
a2.plot(k, st_warm / ETA, color=lm.ACCENT, lw=1.6)
a2.axvline(WARM, color=lm.ACCENT, lw=0.6, ls=":")
a2.set_xscale("log"); a2.set_xlim(1, K); a2.set_ylim(0, 1.08)
a2.set_xlabel("step $k$"); a2.set_ylabel("median step taken $/\\ \\eta_{\\mathrm{peak}}$")
a2.set_title("(b) the step actually taken", loc="left")
a2.text(12, 0.6, "constant $\\eta$", color="#5f646c", fontsize=8)
a2.text(1.4, 0.13, "200-step\nlinear warmup", color=lm.ACCENT, fontsize=8)
lm.save(fig, __file__, "ch06_warmup")
