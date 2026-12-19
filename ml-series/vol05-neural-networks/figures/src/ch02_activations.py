"""Chapter 2: activation functions and what they do to space.
 - ch02_activations: step, sigmoid, tanh, ReLU side by side
 - ch02_collapse:    a grid pushed through (b) two linear layers, (c) linear+tanh,
                     (d) linear+ReLU. Linear layers keep lines straight and
                     parallel; nonlinearities bend or fold them.
All curves are computed exactly here."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")


def fig_activations():
    z = np.linspace(-4, 4, 801)
    sig = 1 / (1 + np.exp(-z))
    funcs = [
        ("step", np.where(z >= 0, 1.0, 0.0), r"$\mathrm{step}(z)$", (-0.25, 1.25)),
        ("sigmoid", sig, r"$1/(1+e^{-z})$", (-0.25, 1.25)),
        ("tanh", np.tanh(z), r"$\tanh z$", (-1.25, 1.25)),
        ("ReLU", np.maximum(z, 0), r"$\max(0,z)$", (-0.6, 4.2)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.75))
    for ax, (name, y, formula, ylim) in zip(axes, funcs):
        ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
        ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=0)
        if name == "step":
            ax.plot(z[z < 0], y[z < 0], color=lm.ACCENT)
            ax.plot(z[z >= 0], y[z >= 0], color=lm.ACCENT)
            ax.plot([0], [0], "o", ms=3.5, mfc="white", mec=lm.ACCENT, mew=1.1, zorder=5)
            ax.plot([0], [1], "o", ms=3.5, color=lm.ACCENT, zorder=5)
        else:
            ax.plot(z, y, color=lm.ACCENT)
        ax.set_ylim(*ylim)
        ax.set_xlim(-4, 4)
        ax.set_xticks([-4, 0, 4])
        ax.set_title(name, fontsize=9.5, color=lm.INK)
        ax.text(0.04, 0.93, formula, transform=ax.transAxes, fontsize=8.5,
                va="top", color=lm.INK)
        ax.set_xlabel("$z$", labelpad=1)
    axes[0].set_yticks([0, 1]); axes[1].set_yticks([0, 0.5, 1])
    axes[2].set_yticks([-1, 0, 1]); axes[3].set_yticks([0, 2, 4])
    # small annotation: sigmoid output is a probability-like number
    lm.annotate(axes[1], "0.5 at $z=0$", xy=(0, 0.5), xytext=(0.6, 0.15), color=lm.GRAY)
    lm.annotate(axes[3], "kink", xy=(0, 0), xytext=(-3.6, 1.6), color=lm.GRAY)
    fig.tight_layout(w_pad=1.2)
    lm.save(fig, __file__, "ch02_activations")


def grid_lines(lim=1.6, n=9, m=200):
    ts = np.linspace(-lim, lim, m)
    vals = np.linspace(-lim, lim, n)
    horiz = [np.stack([ts, np.full(m, v)]) for v in vals]   # y = const
    vert = [np.stack([np.full(m, v), ts]) for v in vals]    # x = const
    return horiz, vert


def fig_collapse():
    W1 = np.array([[1.2, 0.6], [-0.4, 0.9]])
    b1 = np.array([0.3, -0.2])
    W2 = np.array([[0.8, -0.7], [0.5, 0.6]])
    b2 = np.array([-0.1, 0.2])
    maps = [
        ("(a) input space", lambda P: P),
        ("(b) two linear layers", lambda P: W2 @ (W1 @ P + b1[:, None]) + b2[:, None]),
        ("(c) linear, then tanh", lambda P: np.tanh(W1 @ P + b1[:, None])),
        ("(d) linear, then ReLU", lambda P: np.maximum(W1 @ P + b1[:, None], 0)),
    ]
    horiz, vert = grid_lines()
    # a little "face" of landmark points so you can track where things go
    th = np.linspace(0, 2 * np.pi, 120)
    circle = np.stack([1.1 * np.cos(th), 1.1 * np.sin(th)])
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.9))
    for ax, (title, f) in zip(axes, maps):
        for L in horiz:
            Q = f(L); ax.plot(Q[0], Q[1], color=lm.ACCENT, lw=0.7, alpha=0.85)
        for L in vert:
            Q = f(L); ax.plot(Q[0], Q[1], color=lm.CORAL, lw=0.7, alpha=0.85)
        C = f(circle)
        ax.plot(C[0], C[1], color=lm.GOLD, lw=1.6)
        O = f(np.zeros((2, 1)))
        ax.plot(O[0], O[1], "o", color=lm.INK, ms=3, zorder=6)
        if title.startswith("(d)"):
            ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0); ax.axvline(0, color="#BBBBBB", lw=0.6, zorder=0)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=8.5)
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch02_collapse")


if __name__ == "__main__":
    fig_activations()
    fig_collapse()
