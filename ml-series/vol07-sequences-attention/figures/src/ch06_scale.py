"""Chapter 6: why scaled dot-product attention divides by sqrt(d_k).

Random queries and keys with independent N(0,1) components (seeded).

  ch06_scale.pdf  (a) distribution of raw scores q.k for d_k = 4, 64, 512;
                  (b) the largest softmax weight over n = 10 keys, raw vs scaled;
                  (c) the size of the softmax Jacobian ||diag(a) - a a^T||_F,
                      raw vs scaled (how much gradient reaches the scores).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

rng = np.random.default_rng(6)
N_KEYS, TRIALS = 10, 4000


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def stats(d, scale):
    q = rng.standard_normal((TRIALS, 1, d))
    k = rng.standard_normal((TRIALS, N_KEYS, d))
    s = (q * k).sum(-1) / (np.sqrt(d) if scale else 1.0)
    a = softmax(s)
    jac = np.sqrt(np.maximum((a ** 2).sum(-1) - 2 * (a ** 3).sum(-1) + ((a ** 2).sum(-1)) ** 2, 0))
    return s, a.max(-1).mean(), jac.mean()


fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25),
                                 gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 1]))

# (a) raw score distributions
cols = {4: lm.GOLD, 64: lm.CORAL, 512: lm.ACCENT}
for d in (4, 64, 512):
    s, _, _ = stats(d, False)
    a1.hist(s.ravel(), bins=np.linspace(-80, 80, 241), density=True, histtype="stepfilled",
            color=cols[d], alpha=0.28, lw=0)
    a1.hist(s.ravel(), bins=np.linspace(-80, 80, 241), density=True, histtype="step",
            color=cols[d], lw=1.0)
    print(f"d={d}: std of raw scores {s.std():.2f} (sqrt d = {np.sqrt(d):.2f})")
xx = np.linspace(-6, 6, 300)
a1.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=lm.BLUE, lw=1.1, ls=(0, (2.5, 1.5)))
lm.annotate(a1, "all three after\n" + r"dividing by $\sqrt{d_k}$", (1.2, 0.33), (14, 0.33),
            color=lm.BLUE)
lm.annotate(a1, r"$d_k=4$, sd $2$", (2.6, 0.13), (14, 0.2), color=lm.WARN)
lm.annotate(a1, r"$d_k=64$, sd $8$", (9, 0.03), (24, 0.105), color=lm.CORAL)
lm.annotate(a1, r"$d_k=512$" + "\n" + r"sd $22.6$", (-28, 0.012), (-72, 0.11), color=lm.ACCENT)
a1.set_xlim(-75, 75)
a1.set_ylim(0, 0.42)
a1.set_yticks([0, 0.2, 0.4])
a1.set_xlabel(r"raw score $\mathbf{q}\cdot\mathbf{k}$")
a1.set_ylabel("density")
a1.set_title("(a) raw scores spread out", loc="left", fontsize=8.5)

# (b) and (c) vs d
ds = 2 ** np.arange(0, 11)
res = {sc: np.array([stats(d, sc)[1:] for d in ds]) for sc in (False, True)}
for sc, col, lab in [(False, lm.CORAL, r"raw $\mathbf{q}\cdot\mathbf{k}$"),
                     (True, lm.BLUE, r"scaled $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$")]:
    a2.plot(ds, res[sc][:, 0], "-o", color=col, ms=2.8, lw=1.4)
    a3.plot(ds, res[sc][:, 1], "-o", color=col, ms=2.8, lw=1.4)
for d, r in zip(ds, res[False]):
    print(f"raw d={d}: max weight {r[0]:.3f}, |J| {r[1]:.4f}")
for d, r in zip(ds, res[True]):
    print(f"scaled d={d}: max weight {r[0]:.3f}, |J| {r[1]:.4f}")
for ax in (a2, a3):
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 64, 512])
    ax.set_xticklabels(["1", "8", "64", "512"])
    ax.set_xlabel(r"key dimension $d_k$")
a2.axhline(0.1, color=lm.GRAY, lw=0.6, ls=":")
a2.text(1.1, 0.13, "uniform = 0.1", fontsize=7, color=lm.GRAY)
a2.set_ylim(0, 1.05)
a2.set_title("(b) largest of 10 weights", loc="left", fontsize=8.5)
a2.text(5, 0.78, "raw", color=lm.CORAL, fontsize=8.5, ha="right")
a2.text(64, 0.4, "scaled", color=lm.BLUE, fontsize=8.5, ha="center")
a3.set_ylim(0, 0.62)
a3.set_title("(c) gradient reaching scores", loc="left", fontsize=8.5)
a3.set_ylabel(r"$\|\mathrm{diag}(\alpha)-\alpha\alpha^{\mathsf{T}}\|_F$", fontsize=8)
a3.text(40, 0.07, "raw", color=lm.CORAL, fontsize=8.5, ha="right")
a3.text(64, 0.4, "scaled", color=lm.BLUE, fontsize=8.5, ha="center")
lm.save(fig, __file__, "ch06_scale")
