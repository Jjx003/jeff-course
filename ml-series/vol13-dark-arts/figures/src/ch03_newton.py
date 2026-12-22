"""Ch 3: what five Newton-Schulz iterations do to singular values."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
A, B, C = 3.4445, -4.7750, 2.0315


def quintic(x):
    return A * x + B * x ** 3 + C * x ** 5


def cubic(x):
    return 1.5 * x - 0.5 * x ** 3


if __name__ == "__main__":
    fig, axs = lm.figure("text", aspect=0.45, ncols=2)
    ax = axs[0]
    x = np.linspace(0, 1.25, 400)
    ax.plot(x, x, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.plot(x, cubic(x), color=lm.BLUE, lw=1.5)
    ax.plot(x, quintic(x), color=lm.ACCENT, lw=1.8)
    ax.axhline(1, color=lm.GRAY, lw=0.5)
    ax.set_xlim(0, 1.25); ax.set_ylim(0, 1.35)
    ax.set_xlabel(r"singular value in, $\sigma$"); ax.set_ylabel("singular value out")
    ax.set_title("(a) one iteration", loc="left")
    ax.text(0.30, 1.22, "Muon's quintic", color=lm.ACCENT, fontsize=8)
    ax.text(0.55, 0.52, "classic cubic", color=lm.BLUE, fontsize=8)
    ax.text(0.33, 0.12, r"$y=\sigma$", color=lm.GRAY, fontsize=8)
    ax = axs[1]
    s = np.logspace(-3, 0, 400)
    for n, alpha in ((1, 0.35), (2, 0.5), (3, 0.65), (5, 1.0)):
        y = s.copy()
        for _ in range(n):
            y = quintic(y)
        ax.plot(s, y, color=lm.ACCENT, lw=1.6 if n == 5 else 1.0, alpha=alpha)
        if n < 5:
            i = np.searchsorted(y, 0.3)
            ax.text(s[min(i, 399)] * 0.8, 0.3, f"{n}", color=lm.ACCENT, fontsize=7.5, alpha=min(1, alpha + 0.2), ha="right")
    y = s.copy()
    for _ in range(5):
        y = cubic(y)
    ax.plot(s, y, color=lm.BLUE, lw=1.2)
    ax.axhspan(0.68, 1.2, color=lm.GOLD, alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1.4)
    ax.set_xlabel(r"singular value in, $\sigma$ (log)"); ax.set_ylabel("after $n$ iterations")
    ax.set_title("(b) iterated", loc="left")
    ax.text(1.2e-3, 1.25, "5 quintic steps", color=lm.ACCENT, fontsize=8)
    ax.text(0.2, 0.12, "5 cubic\nsteps", color=lm.BLUE, fontsize=8)
    fig.tight_layout(w_pad=1.0)
    y = s.copy()
    for _ in range(5):
        y = quintic(y)
    lo = s[np.argmax(y > 0.68)]
    print("quintic5 range for sigma>=%.4f: %.3f..%.3f" % (lo, y[s >= lo].min(), y[s >= lo].max()))
    print("quintic5(1e-3)=%.3f cubic5(1e-3)=%.4f; quintic5(1)=%.3f" % (y[0], 1e-3 * 1.5 ** 5, y[-1]))
    lm.save(fig, __file__, "ch03_newton")
