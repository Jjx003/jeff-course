"""Ch 6: training a reward model on an AI judge's probabilities.

(a) The soft-label loss for one comparison,
    L(Delta) = -q log sigma(Delta) - (1 - q) log sigma(-Delta),
for judge confidences q = 0.6, 0.8, 0.95 and q = 1 (a hard verdict). Each
curve is minimised at Delta = log(q / (1 - q)) (dots); for q = 1 the minimum
is at infinity.
(b) A synthetic experiment. Responses have 8 features; the "true" reward is
linear, r = w . phi, and a calibrated judge reports q = sigma(r_A - r_B).
A linear reward model is fitted to 300 judged pairs (gradient descent, 5000
steps, L2 weight 1e-3) with three kinds of label: soft (q itself), argmax
(1 if q > 0.5) and sampled (1 with probability q). Points are 250 held-out
pairs: learned margin vs true margin. Seeded.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, (a1, a2) = lm.figure("wide", aspect=0.38, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.3))
D = np.linspace(-3, 5, 400)
L = lambda q, D: -q * np.log(sig(D)) - (1 - q) * np.log(sig(-D))
cols = {0.6: lm.GOLD, 0.8: lm.PURPLE, 0.95: lm.ACCENT, 1.0: lm.CORAL}
for q, col in cols.items():
    a1.plot(D, L(q, D), color=col, lw=1.7)
    if q < 1:
        m = np.log(q / (1 - q))
        a1.plot(m, L(q, m), "o", ms=4.5, color=col, mec="white", mew=0.7, zorder=4)
a1.text(4.05, 1.42, "$q=0.6$", color=lm.GOLD, fontsize=7.5)
a1.text(3.6, 0.98, "$q=0.8$", color=lm.PURPLE, fontsize=7.5)
a1.text(3.9, 0.36, "$q=0.95$", color=lm.ACCENT, fontsize=7.5)
lm.annotate(a1, "minimum at $\\Delta=\\log\\frac{q}{1-q}$", xy=(np.log(4), L(0.8, np.log(4))),
            xytext=(-0.9, 2.45))
lm.annotate(a1, "$q=1$ (a verdict):\nno minimum", xy=(3.4, L(1.0, 3.4)),
            xytext=(-2.85, 0.1), color=lm.CORAL)
a1.set_xlim(-3, 5); a1.set_ylim(0, 3.0)
a1.set_xlabel("reward margin $\\Delta = r_A - r_B$")
a1.set_ylabel("loss for one pair")
a1.set_title("(a) the soft-label loss", loc="left", fontsize=8.5)

rng = np.random.default_rng(4)
d, M, Mt = 8, 300, 250
w = rng.standard_normal(d); w *= 2.0 / np.linalg.norm(w)
F = rng.standard_normal((M, d)); Ft = rng.standard_normal((Mt, d))
q = sig(F @ w)
labels = {"soft": q, "argmax": (q > 0.5) * 1.0, "sampled": (rng.random(M) < q) * 1.0}
style = {"soft": lm.ACCENT, "argmax": lm.CORAL, "sampled": lm.GRAY}
tr = Ft @ w
for k, t in labels.items():
    v = np.zeros(d)
    for _ in range(5000):
        v -= 0.5 * (F.T @ (sig(F @ v) - t) / M + 1e-3 * v)
    pr = Ft @ v
    slope = (pr @ tr) / (tr @ tr)
    acc = np.mean(np.sign(pr) == np.sign(tr))
    print(f"{k}: slope {slope:.2f}, sign agreement {acc:.3f}")
    a2.scatter(tr, pr, s=6, color=style[k], alpha=0.55 if k != "soft" else 0.8, lw=0,
               zorder=3 if k == "soft" else 2)
a2.plot([-6, 6], [-6, 6], color=lm.INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
a2.text(2.6, 11.0, "argmax labels:\nright order,\nfour times too sure", color=lm.CORAL,
        fontsize=7.5, va="top")
lm.annotate(a2, "soft labels:\non the diagonal", xy=(4.2, 4.1), xytext=(2.4, -5.5), color=lm.ACCENT)
a2.text(-6.2, 4.3, "sampled labels:\nright scale, noisier", color="#666B73", fontsize=7.5)
a2.set_xlim(-6.5, 6.5); a2.set_ylim(-13, 13)
a2.set_xlabel("true margin $r_A - r_B$ (held-out pairs)")
a2.set_ylabel("learned margin")
a2.set_title("(b) what each kind of label teaches", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_soft")
