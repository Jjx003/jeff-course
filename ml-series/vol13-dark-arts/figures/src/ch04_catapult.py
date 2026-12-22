"""Ch 4: the catapult in the smallest possible model.

L(u, v) = (uv - 1)^2 / 2. Every point on the hyperbola uv = 1 is a global
minimum, with sharpness (top Hessian eigenvalue) u^2 + v^2. Plain gradient
descent from (2.8, 0.15) at three step sizes (exact arithmetic). Panel (d)
tracks the imbalance u^2 - v^2, which each step multiplies by 1 - eta^2 r^2
and which fixes the landing sharpness, sqrt((u^2 - v^2)^2 + 4).
Figure: ch04_catapult.pdf.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm

U0, V0 = 2.8, 0.15


def gd(eta, T=60):
    u, v = U0, V0
    out = []
    for _ in range(T):
        r = u * v - 1
        H = np.array([[v * v, 2 * u * v - 1], [2 * u * v - 1, u * u]])
        out.append((u, v, 0.5 * r * r, np.linalg.eigvalsh(H).max()))
        u, v = u - eta * r * v, v - eta * r * u
    return np.array(out)


if __name__ == "__main__":
    lm.setup(accent="9A6B12")
    etas = [0.05, 0.3, 0.4]
    cols = {0.05: lm.BLUE, 0.3: lm.GOLD, 0.4: lm.CORAL}
    runs = {e: gd(e, 400) for e in etas}
    for e, r in runs.items():
        print(e, "lam0", r[0, 3], "peak loss", r[:, 2].max(), "end", r[-1])
    fig, (a0, a1, a2, a3) = lm.figure("wide", aspect=0.29, ncols=4,
                                      gridspec_kw={"width_ratios": [1.1, 1, 1, 1], "wspace": 0.62})
    ug = np.linspace(-0.3, 3.2, 300); vg = np.linspace(-0.3, 3.2, 300)
    UU, VV = np.meshgrid(ug, vg)
    a0.contourf(UU, VV, np.log(0.5 * (UU * VV - 1) ** 2 + 1e-2), levels=16, cmap=lm.cmap(), alpha=0.85)
    hu = np.linspace(0.32, 3.2, 300)
    a0.plot(hu, 1 / hu, color=lm.INK, lw=1.1)
    for e in etas:
        r = runs[e][:30]
        a0.plot(r[:, 0], r[:, 1], "-", color=cols[e], lw=0.9, alpha=0.9)
        a0.plot(r[:, 0], r[:, 1], "o", color=cols[e], ms=1.8)
        a0.plot(runs[e][-1, 0], runs[e][-1, 1], "*", color=cols[e], ms=8, mec=lm.INK, mew=0.4, zorder=5)
    a0.plot(U0, V0, "o", color=lm.INK, ms=4, zorder=6)
    a0.annotate("minima:\n$uv=1$", xy=(0.5, 2.0), xytext=(1.25, 2.55), fontsize=7.5,
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7))
    a0.text(U0 - 0.12, V0 - 0.1, "start", fontsize=7.5, ha="right", va="top")
    a0.set_xlim(-0.3, 3.2); a0.set_ylim(-0.3, 3.2)
    a0.set_xlabel("$u$"); a0.set_ylabel("$v$")
    a0.set_title("(a) paths", loc="left")
    for e in etas:
        r = runs[e][:40]
        a1.semilogy(r[:, 2] + 1e-12, "-", color=cols[e], lw=1.4)
        a2.plot(r[:, 3], "-", color=cols[e], lw=1.4)
        a2.axhline(2 / e, color=cols[e], lw=0.8, ls=":")
        a3.plot(r[:, 0] ** 2 - r[:, 1] ** 2, "-", color=cols[e], lw=1.4)
    a1.set_ylim(1e-6, 20)
    a1.set_xlabel("step"); a1.set_ylabel("loss")
    a1.set_title("(b) loss", loc="left")
    a1.text(4, 6, r"$\eta=0.4$", color=cols[0.4], fontsize=7.5)
    a1.text(14, 0.5, r"$\eta=0.3$", color=cols[0.3], fontsize=7.5)
    a1.text(25, 3e-4, r"$\eta=0.05$", color=cols[0.05], fontsize=7.5)
    a2.set_ylim(0, 11)
    a2.set_xlabel("step"); a2.set_ylabel(r"sharpness $\lambda_{\max}$")
    a2.set_title(r"(c) sharpness", loc="left")
    a2.text(39, 2 / 0.3 + 0.2, r"$2/0.3$", color=cols[0.3], fontsize=7, ha="right", va="bottom")
    a2.text(39, 2 / 0.4 + 0.2, r"$2/0.4$", color=cols[0.4], fontsize=7, ha="right", va="bottom")
    a3.axhline(0, color=lm.GRAY, lw=0.6)
    a3.set_ylim(-1, 8.6)
    a3.set_xlabel("step"); a3.set_ylabel(r"imbalance $u^2-v^2$")
    a3.set_title("(d) imbalance", loc="left")
    a3.text(39, 7.3, r"$\eta=0.05$", color=cols[0.05], fontsize=7.5, ha="right", va="top")
    a3.text(39, 4.55, r"$\eta=0.3$", color=cols[0.3], fontsize=7.5, ha="right", va="bottom")
    a3.text(39, 0.4, r"$\eta=0.4$", color=cols[0.4], fontsize=7.5, ha="right", va="bottom")
    lm.save(fig, __file__, "ch04_catapult")
