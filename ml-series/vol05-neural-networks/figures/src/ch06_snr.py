"""Chapter 6: Adam's step is set by the signal-to-noise ratio, not the size.
For each SNR r = mu/sigma, feed Adam (beta1=0.9, beta2=0.999, eta=1) a stream
of i.i.d. gradients g ~ N(mu, sigma^2) for 6,000 steps and record its steps
over the last 3,000. Dots: mean step; band: 10th-90th percentile.
Done for sigma = 1e-3 and sigma = 1e3 (same dots: the scale cancels).
Curve: the prediction r / sqrt(1 + r^2). Dashed: what SGD's step does
(proportional to mu, so it depends on the gradient's size)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
b1, b2, eps = 0.9, 0.999, 1e-8
rs = np.geomspace(0.01, 100, 25)
K, burn = 6000, 3000


def adam_steps(mu, sigma, seed):
    rng = np.random.default_rng(seed)
    g = mu + sigma * rng.standard_normal(K)
    m = v = 0.0; out = []
    for k in range(1, K + 1):
        m = b1 * m + (1 - b1) * g[k - 1]
        v = b2 * v + (1 - b2) * g[k - 1] ** 2
        out.append((m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps))
    return np.array(out[burn:])


stats = {}
for sigma in (1e-3, 1e3):
    rows = []
    for i, r in enumerate(rs):
        st = adam_steps(r * sigma, sigma, seed=i)
        rows.append((st.mean(), *np.percentile(st, [10, 90])))
    stats[sigma] = np.array(rows)
print("max |difference| between scales:", np.abs(stats[1e-3] - stats[1e3]).max())
pred = rs / np.sqrt(1 + rs ** 2)
print("max |mean - prediction|:", np.abs(stats[1e3][:, 0] - pred).max())

fig, ax = lm.figure("text", aspect=0.56)
s = stats[1e3]
rr = np.geomspace(0.01, 100, 300)
ax.fill_between(rs, s[:, 1], s[:, 2], color=lm.ACCENT, alpha=0.13, lw=0)
ax.plot(rr, rr / np.sqrt(1 + rr ** 2), color=lm.ACCENT, lw=1.8)
ax.plot(rs, s[:, 0], "o", color=lm.ACCENT, ms=3.2, mfc="white", mew=1.0)
ax.set_xscale("log")
ax.axhline(1, color=lm.GRAY, lw=0.7, ls=":")
ax.set_xlim(0.01, 100); ax.set_ylim(-0.12, 1.25)
ax.set_xlabel("signal-to-noise ratio of the gradient, $r = \\mu/\\sigma$")
ax.set_ylabel("Adam's step $/\\ \\eta$")
lm.annotate(ax, "prediction $\\dfrac{r}{\\sqrt{1+r^2}}$", xy=(0.6, 0.6 / np.sqrt(1.36)),
            xytext=(0.03, 0.72), color=lm.ACCENT)
ax.text(30, 1.04, "clean signal: step $\\approx \\eta$", fontsize=7.5, ha="center", color=lm.INK)
ax.text(0.012, 0.2, "mostly noise:\nstep $\\approx \\eta\\, r$", fontsize=7.5, color=lm.INK)
ax.text(2.4, 0.33, "band: 10th–90th\npercentile of the steps", fontsize=7.5, color=lm.ACCENT, alpha=0.9)
ax.text(2.4, 0.12, "(identical for $\\sigma=10^{-3}$ and $\\sigma=10^{3}$)", fontsize=7, color="#555555")
lm.save(fig, __file__, "ch06_snr")
