"""Chapter 3: the exponential family's log-partition function.
Figure ch03_logpartition: (a) Bernoulli A(eta) = log(1 + e^eta) with tangent
lines whose slopes are the means sigma(eta); (b) those slopes plotted: the
logistic sigmoid, mapping natural parameter -> mean.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def sig(x):
    return 1 / (1 + np.exp(-x))


def fig_logpartition():
    eta = np.linspace(-5, 5, 500)
    Aeta = np.log1p(np.exp(eta))
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45))
    ax = axes[0]
    ax.plot(eta, Aeta, color=A, lw=2.0, zorder=3)
    pts = [(-2.5, lm.BLUE), (0.0, lm.PURPLE), (2.0, lm.CORAL)]
    for e0, c in pts:
        a0 = np.log1p(np.exp(e0)); s0 = sig(e0)
        xs = np.linspace(e0 - 2.0, e0 + 2.0, 10)
        ax.plot(xs, a0 + s0 * (xs - e0), color=c, lw=1.0, ls=(0, (4, 2)), zorder=4)
        ax.scatter([e0], [a0], s=16, color=c, zorder=4)
    ax.text(-2.9, 0.62, f"slope {sig(-2.5):.2f}", color=lm.BLUE, fontsize=7.5, ha="center")
    ax.text(-0.75, 1.35, f"slope {sig(0):.2f}", color=lm.PURPLE, fontsize=7.5, ha="right")
    ax.text(1.2, 3.15, f"slope {sig(2.0):.2f}", color=lm.CORAL, fontsize=7.5, ha="right")
    ax.text(-4.8, 3.6, r"$A(\eta)=\log(1+e^{\eta})$", color=A, fontsize=8.5, ha="left")
    ax.set_xlim(-5, 5); ax.set_ylim(-0.3, 5.3)
    ax.set_xlabel(r"natural parameter $\eta$ (log-odds)")
    ax.set_ylabel(r"log-normaliser $A(\eta)$")
    ax.set_title("(a) a convex bowl; its slopes are means", loc="left", fontsize=8.5)

    ax = axes[1]
    ax.plot(eta, sig(eta), color=A, lw=2.0)
    for e0, c in pts:
        ax.plot([e0, e0], [0, sig(e0)], color=c, lw=0.7, ls=(0, (2, 2)))
        ax.plot([-5, e0], [sig(e0), sig(e0)], color=c, lw=0.7, ls=(0, (2, 2)))
        ax.scatter([e0], [sig(e0)], s=16, color=c, zorder=4)
    ax.text(0.6, 0.30, "slope of $A$ at $\\eta$:\n" r"$\sigma(\eta)=1/(1+e^{-\eta})$",
            color=A, fontsize=8.5, ha="left")
    ax.set_xlim(-5, 5); ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"natural parameter $\eta$")
    ax.set_ylabel(r"mean $\theta=\mathbb{E}[x]$")
    ax.set_title("(b) slope of $A$ = the logistic sigmoid", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch03_logpartition")


if __name__ == "__main__":
    fig_logpartition()
