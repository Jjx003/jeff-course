"""Ch 4: a two-parameter toy of self-stabilisation at the edge of stability.

L(x, y) = a/2 (x - x*)^2 + 1/2 S(x) y^2 with S(x) = exp(x): moving right
lowers the first term but sharpens the valley in y (progressive sharpening).
Gradient descent with a tiny noise floor on y (seeded); exact otherwise.
Figure: ch04_selfstab.pdf.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm

A, XM = 0.02, np.log(6.0)


def run(eta, T=700, x0=-1.0, y0=0.01, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    x, y = x0, y0
    out = []
    for _ in range(T):
        S = np.exp(x)
        out.append((x, y, 0.5 * A * (x - XM) ** 2 + 0.5 * S * y * y, S))
        gx = A * (x - XM) + 0.5 * S * y * y
        gy = S * y
        x, y = x - eta * gx, y - eta * gy + noise * rng.standard_normal()
    return np.array(out)


if __name__ == "__main__":
    lm.setup(accent="9A6B12")
    TMAX = 420.0  # in units of "time" = eta * step
    runs = {e: run(e, T=int(TMAX / e), noise=0.0 if e == 0.01 else 0.01) for e in (0.01, 0.4, 0.6)}
    cols = {0.01: lm.GRAY, 0.4: lm.BLUE, 0.6: lm.ACCENT}
    for e, r in runs.items():
        print(e, "final S", r[-100:, 3].mean(), "2/eta", 2 / e)
    fig, (a0, a1, a2) = lm.figure("wide", aspect=0.31, ncols=3,
                                  gridspec_kw={"width_ratios": [1.1, 1, 1], "wspace": 0.45})
    # (a) landscape
    xg = np.linspace(-1.2, 2.0, 300); yg = np.linspace(-0.45, 0.45, 200)
    XX, YY = np.meshgrid(xg, yg)
    LL = 0.5 * A * (XX - XM) ** 2 + 0.5 * np.exp(XX) * YY ** 2
    a0.contourf(XX, YY, np.log(LL + 1e-3), levels=18, cmap=lm.cmap(), alpha=0.9)
    r = runs[0.6]
    a0.plot(r[:, 0], r[:, 1], color=lm.CORAL, lw=0.45, alpha=0.9)
    a0.plot(r[0, 0], r[0, 1], "o", color=lm.INK, ms=3)
    a0.plot(XM, 0, "*", color=lm.INK, ms=6)
    a0.text(XM, -0.08, "minimum", fontsize=7, ha="center", va="top")
    a0.axvline(np.log(2 / 0.6), color=lm.INK, lw=0.8, ls=":")
    a0.text(np.log(2 / 0.6) - 0.05, 0.36, r"$S(x)=2/\eta$", fontsize=7.5, ha="right")
    a0.set_xlabel("$x$ (lowers the loss, sharpens $y$)")
    a0.set_ylabel("$y$ (the sharp direction)")
    a0.set_title(r"(a) GD at $\eta=0.6$", loc="left")
    # (b) sharpness vs time
    for e, r in runs.items():
        t = e * np.arange(len(r))
        a1.plot(t, r[:, 3], color=cols[e], lw=1.0 if e != 0.01 else 1.4)
        if e != 0.01:
            a1.axhline(2 / e, color=cols[e], lw=0.8, ls=":")
    a1.text(415, 6.25, "gradient flow", fontsize=7.5, ha="right", color=lm.GRAY)
    a1.text(430, 4.3, r"$\eta=0.4$, $2/\eta=5$", fontsize=7, ha="right", va="center", color=lm.BLUE)
    a1.text(430, 2.5, r"$\eta=0.6$, $2/\eta\approx3.3$", fontsize=7, ha="right", va="center", color=lm.ACCENT)
    a1.set_ylim(0, 7.0)
    a1.set_xlabel(r"time $=\eta\times$step"); a1.set_ylabel("sharpness $S(x_t)$")
    a1.set_title("(b) sharpness", loc="left")
    # (c) loss
    for e, r in runs.items():
        t = e * np.arange(len(r))
        a2.semilogy(t, r[:, 2], color=cols[e], lw=0.8 if e != 0.01 else 1.4)
    a2.set_xlabel(r"time $=\eta\times$step"); a2.set_ylabel("loss (log scale)")
    a2.set_title("(c) loss", loc="left")
    lm.save(fig, __file__, "ch04_selfstab")
