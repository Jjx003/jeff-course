"""Ch 2: why LoRA scales its update by alpha/r.

One LoRA layer (k = d = 1024), A initialised uniform in +/- 1/sqrt(k),
B = 0. Take ONE Adam step (which, at step 1 with bias correction, moves each
parameter by eta * sign(gradient)) on a random input x and upstream
gradient g, and measure how much the layer's output on x changes,
||dW x||, as a function of rank r, for three choices of the scale s.
Averaged over 2000 random draws; normalised to the r = 1 value.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
k = d = 1024
eta, alpha = 1e-3, 16
ranks = 2 ** np.arange(0, 9)
scales = {"1": lambda r: 1.0, "alpha/r": lambda r: alpha / r, "alpha/sqrt r": lambda r: alpha / np.sqrt(r)}
out = {n: np.zeros(len(ranks)) for n in scales}
for seed in range(2000):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(k); g = rng.standard_normal(d)
    for j, r in enumerate(ranks):
        A = rng.uniform(-1 / np.sqrt(k), 1 / np.sqrt(k), (r, k))
        for n, f in scales.items():
            s = f(r)
            gradB = s * np.outer(g, A @ x)            # dL/dB = s g (A x)^T
            dB = -eta * np.sign(gradB)                # first Adam step
            out[n][j] += np.linalg.norm(s * dB @ (A @ x)) / 2000
fig, ax = lm.figure(1.42, aspect=1.05)   # tight bbox comes out ~1.7in wide
cols = {"1": lm.CORAL, "alpha/r": lm.ACCENT, "alpha/sqrt r": lm.GOLD}
labs = {"1": r"$s=1$", "alpha/r": r"$s=\alpha/r$", "alpha/sqrt r": r"$s=\alpha/\sqrt{r}$"}
ypos = {"1": 120, "alpha/r": 0.45, "alpha/sqrt r": 28}
xpos = {"1": 1.2, "alpha/r": 6, "alpha/sqrt r": 1.2}
for n in scales:
    y = out[n] / out[n][0]
    print(n, y.round(2))
    ax.loglog(ranks, y, color=cols[n], marker="o", ms=2.5, lw=1.3)
    ax.text(xpos[n], ypos[n], labs[n], color=cols[n], fontsize=8.5)
ax.set_xlabel("rank $r$", fontsize=8.5)
ax.set_ylabel("output change\n(relative to $r=1$)", fontsize=8.5)
ax.set_xticks([1, 16, 256]); ax.set_xticklabels(["1", "16", "256"])
ax.tick_params(labelsize=8)
ax.set_ylim(0.3, 600)
lm.save(fig, __file__, "ch02_scaling")
