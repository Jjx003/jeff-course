"""Ch 4: estimating a KL divergence from samples.

One next-token distribution over K = 50 tokens: pi_ref = softmax(z), and
pi = softmax(z + s * d) for fixed random z, d (seeded) and a scale s.
For a token y ~ pi, with log-ratio l = log pi(y) - log pi_ref(y):
  k1 = l                       (the plain log-ratio; unbiased)
  k3 = exp(-l) - 1 + l         (Schulman's estimator; unbiased, never negative)
Both have expectation KL(pi || pi_ref) exactly. (a) Their distributions
(probability-weighted, exact) at s = 0.5. (b) Standard deviation divided by
the true KL, as s varies. Everything is computed exactly from the pmf.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(0)
K = 50
z = rng.normal(0, 1.5, K); dd = rng.normal(0, 1, K)


def sm(x):
    p = np.exp(x - x.max()); return p / p.sum()


pr = sm(z)


def stats(s):
    pt = sm(z + s * dd)
    l = np.log(pt / pr)
    k1, k3 = l, np.exp(-l) - 1 + l
    kl = pt @ l
    sd = lambda k: np.sqrt(pt @ k ** 2 - (pt @ k) ** 2)
    assert abs(pt @ k3 - kl) < 1e-12
    return pt, k1, k3, kl, sd(k1), sd(k3)


pt, k1, k3, kl, s1, s3 = stats(0.5)
print(f"s=0.5: KL={kl:.4f}, sd(k1)={s1:.3f}, sd(k3)={s3:.3f}, P(k1<0)={pt[k1 < 0].sum():.2f}")
fig, (a1, a2) = lm.figure("text", aspect=0.42, ncols=2, gridspec_kw=dict(wspace=0.42))
for vals, col, dx in ((k1, lm.CORAL, 0.0), (k3, lm.ACCENT, 0.0)):
    keep = pt > 2e-3
    a1.vlines(vals[keep] + dx, 0, pt[keep], color=col, lw=1.0, alpha=0.8)
    a1.plot(vals[keep] + dx, pt[keep], "o", ms=2.6, color=col, alpha=0.9)
a1.axvline(kl, color=lm.INK, lw=0.9, ls=(0, (3, 2)))
a1.text(kl - 0.06, 0.265, f"true KL\n= {kl:.2f}", fontsize=7, va="top", ha="right")
a1.text(-1.55, 0.12, "$k_1$: often\nnegative", color=lm.CORAL, fontsize=7.3)
a1.text(0.5, 0.265, "$k_3$: never\nnegative", color=lm.ACCENT, fontsize=7.3, va="top")
a1.set_xlabel("one-token estimate"); a1.set_ylabel(r"probability under $\pi$")
a1.set_title("(a) one token at a time", loc="left", fontsize=8.5)
a1.set_ylim(0, 0.27); a1.set_xlim(-1.7, 1.5)
ss = np.geomspace(0.03, 2.5, 60)
R = np.array([stats(s)[3:] for s in ss])
a2.loglog(R[:, 0], R[:, 1] / R[:, 0], color=lm.CORAL)
a2.loglog(R[:, 0], R[:, 2] / R[:, 0], color=lm.ACCENT)
a2.text(4e-3, 9, "$k_1$", color=lm.CORAL, fontsize=8)
a2.text(4e-3, 1.25, "$k_3$", color=lm.ACCENT, fontsize=8)
a2.set_xlabel("true KL per token (nats)")
a2.set_ylabel("std / true KL")
a2.set_title("(b) relative noise", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_klest")
for s in (0.1, 1.0, 2.5):
    _, _, _, kl, s1, s3 = stats(s)
    print(f"s={s}: KL={kl:.4f} sd1/KL={s1/kl:.2f} sd3/KL={s3/kl:.2f}")
