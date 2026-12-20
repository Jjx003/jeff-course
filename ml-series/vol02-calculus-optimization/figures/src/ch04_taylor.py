"""Chapter 4: Taylor polynomials (the ladder, and the radius) and the best parabola."""
import numpy as np
import matplotlib.pyplot as plt
from math import factorial
from ch04_common import lm

COLS = [lm.CORAL, lm.GOLD, lm.GREEN, lm.BLUE, lm.PURPLE]

def fig_ladder():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.65))
    # (a) e^x about 0
    ax = axs[0]
    x = np.linspace(-3, 2.4, 400)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.plot(x, np.exp(x), color=lm.ACCENT, lw=2.6, zorder=5)
    degs = [1, 2, 3, 4]
    for k, n in enumerate(degs):
        T = sum(x**j / factorial(j) for j in range(n + 1))
        ax.plot(x, T, color=COLS[k], lw=1.2, zorder=4)
    ax.plot([0], [1], "o", ms=4, color=lm.INK, zorder=6)
    ax.set_ylim(-1.5, 9); ax.set_xlim(-3, 2.4)
    ax.text(1.62, 8.4, "$e^x$", color=lm.ACCENT, fontsize=10, ha="right")
    ax.text(2.42, 2.4 + 1.0, "$T_1$", color=COLS[0], fontsize=8.5, va="center")
    ax.text(2.42, 6.28, "$T_2$", color=COLS[1], fontsize=8.5, va="center")
    ax.text(2.42, 8.5, "$T_3$", color=COLS[2], fontsize=8.5, va="center")
    ax.text(2.28, 9.15, "$T_4$", color=COLS[3], fontsize=8.5, ha="center", va="bottom")
    ax.text(-2.92, 2.85, "$T_2$", color=COLS[1], fontsize=8.5, va="center")
    ax.text(-2.92, 0.85, "$T_4$", color=COLS[3], fontsize=8.5, va="center")
    ax.text(-2.65, -0.55, "$T_3$", color=COLS[2], fontsize=8.5, va="center")
    ax.text(-1.25, -0.6, "$T_1$", color=COLS[0], fontsize=8.5, va="center")
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title("(a) $e^x$ about $0$: each rung hugs longer", loc="left", fontsize=8.5)
    # (b) ln(1+x) about 0
    ax = axs[1]
    x = np.linspace(-0.95, 2.2, 500)
    ax.axvspan(-1, 1, color=lm.GOLD, alpha=0.10, lw=0, zorder=0)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.axvline(1, color=lm.GRAY, lw=0.6, ls=(0, (3, 3)), zorder=0)
    for k, n in enumerate([1, 2, 5, 12]):
        T = sum((-1)**(j + 1) * x**j / j for j in range(1, n + 1))
        ax.plot(x, T, color=COLS[k], lw=1.2, zorder=4)
    ax.plot(x, np.log1p(x), color=lm.ACCENT, lw=2.6, zorder=5)
    ax.plot([0], [0], "o", ms=4, color=lm.INK, zorder=6)
    ax.set_ylim(-2.6, 2.6); ax.set_xlim(-0.95, 2.2)
    ax.text(2.15, 1.35, r"$\ln(1+x)$", color=lm.ACCENT, fontsize=10, ha="right")
    ax.text(2.0, 2.08, "$T_1$", color=COLS[0], fontsize=8.5, ha="center", va="bottom")
    ax.text(1.85, -0.25, "$T_2$", color=COLS[1], fontsize=8.5, ha="left")
    ax.text(1.34, 2.38, "$T_5$", color=COLS[2], fontsize=8.5)
    ax.text(1.17, -2.45, "$T_{12}$", color=COLS[3], fontsize=8.5)
    ax.text(0.0, -2.1, "polynomials converge\nfor $-1<x\\leq 1$", fontsize=7.5,
            ha="center", color=lm.WARN)
    ax.text(1.8, -1.6, "they flail\nbeyond $x=1$", fontsize=7.5, ha="center", color=lm.INK)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title(r"(b) $\ln(1+x)$ about $0$: a hug with a range", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch04_taylor_ladder")


def fig_best_parabola():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                            gridspec_kw=dict(width_ratios=[1.0, 1.0]))
    a = 4.0
    f1, f2, f3 = 0.25, -1/32, 3/8 * a**-2.5
    ax = axs[0]
    x = np.linspace(0.2, 12, 400); h = x - a
    ax.plot(x, np.sqrt(x), color=lm.ACCENT, lw=2.6, zorder=5)
    ax.plot(x, 2 + f1*h, color=lm.CORAL, lw=1.2)
    ax.plot(x, 2 + f1*h + 0.5*f2*h**2, color=lm.GREEN, lw=1.4)
    ax.plot(x, 2 + f1*h + 1.5*f2*h**2, color=lm.GRAY, lw=1.1, ls=(0, (4, 2)))
    ax.plot(x, 2 + f1*h - 0.5*f2*h**2, color=lm.GRAY, lw=1.1, ls=(0, (1, 1.6)))
    ax.plot([a], [2], "o", ms=4, color=lm.INK, zorder=6)
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.7)
    kw = dict(fontsize=7.5, va="center", ha="left", clip_on=False)
    ax.text(12.25, 4.56, "bends the wrong way", color=lm.GRAY, **kw)
    ax.text(12.25, 4.0, "tangent line", color=lm.CORAL, **kw)
    ax.text(12.25, 3.46, r"$\sqrt{x}$", color=lm.ACCENT, fontsize=9.5, va="center", clip_on=False)
    ax.text(12.25, 3.0, "best parabola", color=lm.GREEN, **kw)
    ax.text(12.25, 2.0, "too much bend", color=lm.GRAY, **kw)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title(r"(a) candidates touching $\sqrt{x}$ at $x=4$", loc="left", fontsize=8.5)
    # (b) log-log errors
    ax = axs[1]
    hs = np.logspace(-3, 0, 60)
    # high precision so the tiny errors are not swamped by rounding (Chapter 1)
    from decimal import Decimal as Dm, getcontext
    getcontext().prec = 40
    hs_m = np.array([Dm(float(h)) for h in hs], dtype=object)
    t = np.array([(4 + h).sqrt() for h in hs_m], dtype=object)
    F1, F2, F3 = Dm(1)/4, -Dm(1)/32, Dm(3)/8/32
    H = hs_m
    E = lambda T: np.array([float(abs(v)) for v in (t - T)])
    errs = [(E(2 + F1*H), lm.CORAL, "tangent line", 2),
            (E(2 + F1*H + 3*F2/2*H*H), lm.GRAY, "wrong parabola", 2),
            (E(2 + F1*H + F2/2*H*H), lm.GREEN, "best parabola", 3),
            (E(2 + F1*H + F2/2*H*H + F3/6*H*H*H), lm.BLUE, "best cubic", 4)]
    for e, c, name, p in errs:
        ls = (0, (4, 2)) if name == "wrong parabola" else "-"
        ax.loglog(hs, e, color=c, lw=1.5, ls=ls)
    ax.set_xlim(1e-3, 1); ax.set_ylim(1e-14, 1e-1)
    ax.set_xlabel("step $h$", labelpad=1)
    ax.set_ylabel("error at $4+h$", labelpad=1)
    ax.set_title("(b) how fast each error vanishes", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=3.0)
    fig.canvas.draw()
    def online(h0, e, text, c, fac):
        y0 = np.interp(np.log(h0), np.log(hs), np.log(e))
        y0 = np.exp(y0)
        p1 = ax.transData.transform((h0, y0)); p2 = ax.transData.transform((h0*2, y0*2**slope(e)))
        ang = np.degrees(np.arctan2(p2[1]-p1[1], p2[0]-p1[0]))
        ax.text(h0, y0*fac, text, color=c, fontsize=7.5, rotation=ang, rotation_mode="anchor",
                ha="left", va="center")
    def slope(e):
        return np.polyfit(np.log(hs[:10]), np.log(e[:10]), 1)[0]
    online(1.3e-3, errs[1][0], "wrong parabola: slope 2", lm.GRAY, 12)
    online(4e-3, errs[0][0], "tangent: slope 2", lm.CORAL, 0.06)
    online(4e-3, errs[2][0], "best parabola: slope 3", lm.GREEN, 0.05)
    online(1.2e-2, errs[3][0], "best cubic: slope 4", lm.BLUE, 0.04)
    lm.save(fig, __file__, "ch04_best_parabola")


if __name__ == "__main__":
    fig_ladder()
    fig_best_parabola()
