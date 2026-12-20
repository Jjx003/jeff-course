"""Chapter 6: momentum as a noise filter.
(a) A stream of noisy 'gradients' g_k = mu_k + noise, noise ~ N(0, 1), whose
    true mean mu_k (dashed) steps from 1 to -0.5 at k = 200. Exponential
    moving averages m_k = beta m_{k-1} + (1 - beta) g_k with beta = 0.9 and
    beta = 0.99 (bias-corrected, as in Adam).
(b) The weight (1 - beta) beta^j that the average gives to the gradient from
    j steps ago."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(3)
K = 400
mu = np.where(np.arange(1, K + 1) <= 200, 1.0, -0.5)
g = mu + rng.standard_normal(K)


def ema(z, beta):
    m, out = 0.0, []
    for k, zk in enumerate(z, start=1):
        m = beta * m + (1 - beta) * zk
        out.append(m / (1 - beta ** k))
    return np.array(out)


k = np.arange(1, K + 1)
e9, e99 = ema(g, 0.9), ema(g, 0.99)
# empirical check of the variance-reduction factor (1-b)/(1+b) in steady state
for b, e in [(0.9, e9), (0.99, e99)]:
    seg = e[120:200] - 1.0
    print(b, "std of EMA (steady part) %.3f   theory %.3f" % (seg.std(), np.sqrt((1 - b) / (1 + b))))

fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.75, 1], wspace=0.25))
a1.plot(k, g, ".", color=lm.GRAY, ms=2.2, alpha=0.55)
a1.plot(k, mu, color=lm.INK, lw=0.9, ls=(0, (4, 3)))
a1.plot(k, e9, color=lm.CORAL, lw=1.3)
a1.plot(k, e99, color=lm.ACCENT, lw=1.8)
a1.set_ylim(-3.2, 3.6); a1.set_xlim(0, K)
a1.set_xlabel("step $k$"); a1.set_ylabel("gradient component")
a1.set_title("(a) raw gradients and their running averages", loc="left")
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
a1.text(12, 3.15, "raw minibatch gradients (gray dots)", color="#6f747c", fontsize=7.5, bbox=bb)
lm.annotate(a1, "$\\beta=0.9$", xy=(120, e9[119]), xytext=(70, -2.3), color=lm.CORAL)
a1.texts[-1].set_bbox(bb)
lm.annotate(a1, "$\\beta=0.99$: smooth, but slow\nto notice the change", xy=(228, e99[227]),
            xytext=(235, 2.2), color=lm.ACCENT)
a1.texts[-1].set_bbox(bb)
lm.annotate(a1, "true mean", xy=(330, -0.5), xytext=(300, -2.6), color=lm.INK)
a1.texts[-1].set_bbox(bb)

j = np.arange(0, 60)
for b, col, off in [(0.9, lm.CORAL, 0), (0.99, lm.ACCENT, 0)]:
    a2.fill_between(j, (1 - b) * b ** j, step="mid", color=col, alpha=0.25 if b == 0.9 else 0.35, lw=0)
    a2.step(j, (1 - b) * b ** j, where="mid", color=col, lw=1.1)
a2.axvline(10, color=lm.CORAL, lw=0.7, ls=":")
a2.text(11.5, 0.07, "$1/(1-\\beta) = 10$", color=lm.CORAL, fontsize=7.5)
a2.text(30, 0.019, "$\\beta=0.99$: weight\nspread over $\\sim$100 steps", color=lm.ACCENT, fontsize=7.5)
a2.set_xlim(0, 59); a2.set_ylim(0, 0.105)
a2.set_xlabel("steps ago, $j$"); a2.set_ylabel("weight $(1-\\beta)\\beta^{j}$")
a2.set_title("(b) how much each past gradient counts", loc="left")
lm.save(fig, __file__, "ch06_ema")
