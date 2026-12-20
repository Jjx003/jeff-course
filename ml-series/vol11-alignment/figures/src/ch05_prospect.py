"""Ch 5: prospect theory and the KTO loss.

(a) The Kahneman--Tversky value function, with the parameter estimates of
    Tversky & Kahneman (1992): v(z) = z^0.88 for gains, -2.25 (-z)^0.88 for
    losses, z measured from a reference point.
(b) The KTO loss for one example as a function of
    z = beta (r_theta(x, y) - z_0), where r_theta = log pi_theta / pi_ref and
    z_0 is the reference point: desirable examples cost
    lambda_D (1 - sigma(z)), undesirable ones lambda_U (1 - sigma(-z));
    drawn with lambda_D = lambda_U = 1, plus the gradient size (dashed).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda t: 1 / (1 + np.exp(-t))
fig, axes = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.32))
a = axes[0]
z = np.linspace(-10, 10, 801)
v = np.where(z >= 0, np.abs(z) ** 0.88, -2.25 * np.abs(z) ** 0.88)
a.axhline(0, color="#BBBBBB", lw=0.6); a.axvline(0, color="#BBBBBB", lw=0.6)
a.plot(z[z >= 0], v[z >= 0], color=lm.GREEN)
a.plot(z[z <= 0], v[z <= 0], color=lm.CORAL)
a.set_xlim(-10, 10); a.set_ylim(-16, 9)
a.set_xticks([-10, -5, 0, 5, 10]); a.set_yticks([-15, -10, -5, 0, 5])
a.text(3.0, 5.6, "gains: concave\n(diminishing joy)", fontsize=7.3, color=lm.GREEN, ha="center")
a.text(-4.2, -2.6, "losses: convex,\nand steeper", fontsize=7.3, color=lm.CORAL, ha="center")
lm.annotate(a, "losing 10 hurts about\n2.25 times as much as\nwinning 10 pleases", xy=(-9.6, -16 * 0.93),
            xytext=(-1.0, -13.5), color=lm.INK)
a.set_xlabel("outcome relative to the reference point")
a.set_ylabel("subjective value")
a.set_title("(a) Kahneman and Tversky's value function", loc="left", fontsize=8.5)

b = axes[1]
z = np.linspace(-6, 6, 400)
b.axvline(0, color="#BBBBBB", lw=0.6)
b.plot(z, 1 - sig(z), color=lm.GREEN)
b.plot(z, 1 - sig(-z), color=lm.CORAL)
b.plot(z, sig(z) * (1 - sig(z)), color=lm.GRAY, lw=1.0, ls="--")
b.text(-5.8, 0.88, "desirable $y$:\nwants $z$ high", color=lm.GREEN, fontsize=7.3, va="top")
b.text(5.8, 0.88, "undesirable $y$:\nwants $z$ low", color=lm.CORAL, fontsize=7.3, va="top", ha="right")
b.text(2.2, 0.2, "gradient size\n" + r"$\sigma(z)(1-\sigma(z))$", color="#666666", fontsize=7, ha="left")
b.set_xlim(-6, 6); b.set_ylim(0, 1.05)
b.set_xlabel(r"$z=\beta\,(r_\theta(x,y)-z_0)$")
b.set_ylabel("KTO loss for one example")
b.set_title("(b) KTO: one S-curve per kind of label", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_prospect")
