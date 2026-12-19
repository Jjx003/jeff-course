"""Ch02: sample averages vs constant step size.

ch02_tracking.pdf
  (a) the weight each past reward receives in the current estimate after n = 20
      rewards: 1/n for the sample average, alpha(1-alpha)^(n-i) for constant alpha.
  (b) one simulated drifting arm (mean drifts along a slow sine wave,
      unit-variance Gaussian rewards) and the two estimates tracking it.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT

fig, (ax1, ax2) = lm.figure("wide", aspect=0.36, ncols=2,
                            gridspec_kw=dict(width_ratios=[1, 1.55], wspace=0.28))

# (a) weights
n, alpha = 20, 0.2
i = np.arange(1, n + 1)
w_avg = np.full(n, 1 / n)
w_exp = alpha * (1 - alpha) ** (n - i)
print("sum of exp weights + initial weight:", w_exp.sum() + (1 - alpha) ** n)
ax1.bar(i - 0.2, w_avg, width=0.4, color=lm.GRAY, alpha=0.7)
ax1.bar(i + 0.2, w_exp, width=0.4, color=A)
ax1.set_xlabel(r"reward number $i$ (of $n = 20$)")
ax1.set_ylabel("weight in $Q_{n+1}$")
ax1.set_xticks([1, 5, 10, 15, 20])
ax1.text(2.0, 0.072, r"sample average: $1/n$", color=lm.GRAY, fontsize=8)
lm.annotate(ax1, r"constant $\alpha = 0.2$:" "\n" r"$\alpha(1-\alpha)^{n-i}$",
            xy=(19.2, 0.164), xytext=(6.5, 0.15), color=A)
ax1.set_ylim(0, 0.22)
ax1.text(-0.22, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")

# (b) drifting arm
rng = np.random.default_rng(11)
T = 1000
mu = 1.0 * np.sin(2 * np.pi * np.arange(T) / 700)   # slowly drifting mean
r = rng.normal(mu, 1.0)
Q_avg = np.cumsum(r) / np.arange(1, T + 1)
Q_c = np.zeros(T)
q = 0.0
a = 0.05
for t in range(T):
    q += a * (r[t] - q)
    Q_c[t] = q
ts = np.arange(1, T + 1)
ax2.scatter(ts[::4], r[::4], s=1.2, color=lm.GRAY, alpha=0.35, lw=0)
ax2.plot(ts, mu, color=lm.INK, lw=1.4, ls=(0, (4, 2)))
ax2.plot(ts, Q_avg, color=lm.CORAL, lw=1.5)
ax2.plot(ts, Q_c, color=A, lw=1.3)
ax2.set_ylim(-2.6, 2.6)
ax2.set_xlim(0, T)
ax2.set_xlabel("step $t$")
ax2.set_ylabel("value")
lm.annotate(ax2, r"true mean $\mu_t$", xy=(380, mu[379]), xytext=(150, -1.75))
ax2.text(850, Q_avg[849] - 0.28, "sample average", color=lm.CORAL, fontsize=8,
         ha="center", va="top")
lm.annotate(ax2, r"constant $\alpha = 0.05$", xy=(520, Q_c[519]), xytext=(560, 1.9), color=A)
ax2.text(30, -2.45, "grey dots: individual rewards", color=lm.GRAY, fontsize=7.5)
ax2.text(-0.12, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
print("final mu, avg, const:", mu[-1], Q_avg[-1], Q_c[-1])
lm.save(fig, __file__, "ch02_tracking")
