"""Chapter 6: condition number and numerical stability.

Produces
  ch06_condition.pdf  (a) x + y = 2 and x + 1.2 y = b2: nudging b2 from 2.2 to 2.4
                      moves the solution from (1, 1) to (0, 2).
                      (b) all solutions for right-hand sides within 0.1 of b:
                      a long thin ellipse for the ill-conditioned matrix (kappa ~ 22)
                      versus a small disc for a well-conditioned one.
  ch06_digits.pdf     least-squares polynomial fits: rounding error of the normal
                      equations grows like kappa^2 * eps, an SVD-based solver's like
                      kappa * eps. Computed in float64.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")
FAINT = "#D5D9DE"
LBL = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.4)


def fig_condition():
    A = np.array([[1.0, 1.0], [1.0, 1.2]])
    U, s, Vt = np.linalg.svd(A)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"] + 0.4, 2.45))
    plt.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.89, wspace=0.25)
    xs = np.linspace(-2.0, 4.0, 2)
    for ax in (a0, a1):
        ax.axhline(0, color=FAINT, lw=0.8, zorder=0); ax.axvline(0, color=FAINT, lw=0.8, zorder=0)
        ax.set_xlim(-1.6, 3.6); ax.set_ylim(-1.2, 3.4); ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1, 2, 3]); ax.set_yticks([-1, 0, 1, 2, 3])
        ax.set_xlabel(r"$x_1$", fontsize=8); ax.set_ylabel(r"$x_2$", fontsize=8, labelpad=1)
    a0.plot(xs, 2 - xs, color=lm.ACCENT, lw=1.5)
    a0.plot(xs, (2.2 - xs) / 1.2, color=lm.GOLD, lw=1.5)
    a0.plot(xs, (2.4 - xs) / 1.2, color=lm.CORAL, lw=1.3, ls=(0, (4, 2)))
    a0.plot([1], [1], "o", color=lm.GOLD, ms=5, zorder=5, mec="white", mew=0.6)
    a0.plot([0], [2], "o", color=lm.CORAL, ms=5, zorder=5, mec="white", mew=0.6)
    a0.text(1.0, 3.2, r"$x_1 + x_2 = 2$", color=lm.ACCENT, fontsize=7.5, va="top")
    a0.text(1.0, 2.85, r"$x_1 + 1.2x_2 = 2.2$", color=lm.WARN, fontsize=7.5, va="top")
    a0.text(1.0, 2.5, r"$x_1 + 1.2x_2 = 2.4$", color=lm.CORAL, fontsize=7.5, va="top")
    lm.annotate(a0, r"$(1,1)$", (1, 1), (-0.2, -0.6), color=lm.WARN)
    lm.annotate(a0, r"$(0,2)$", (0, 2), (-1.45, 1.25), color=lm.CORAL)
    a0.set_title("(a) a small nudge, a big jump", fontsize=8.5, loc="left")

    # (b) the set {x : ||A x - b|| <= r}: an ellipse with semi-axes r/sigma_i along v_i
    #     (zoomed in relative to panel (a); the two lines are redrawn faintly)
    a1.set_xlim(-0.5, 2.9); a1.set_ylim(-0.4, 2.6)
    a1.set_xticks([0, 1, 2]); a1.set_yticks([0, 1, 2])
    a1.plot(xs, 2 - xs, color=lm.ACCENT, lw=0.8, alpha=0.35, zorder=0)
    a1.plot(xs, (2.2 - xs) / 1.2, color=lm.GOLD, lw=0.8, alpha=0.5, zorder=0)
    b = np.array([2.0, 2.2]); r = 0.1
    t = np.linspace(0, 2 * np.pi, 400)
    disc = b[:, None] + r * np.vstack([np.cos(t), np.sin(t)])
    E = np.linalg.solve(A, disc)
    a1.fill(E[0], E[1], color="#FBEFD5", zorder=1)
    G = np.array([[1.0, -0.4], [0.4, 1.0]])           # a well-conditioned matrix (kappa = 1)
    bG = G @ np.array([1.0, 1.0])
    EG = np.linalg.solve(G, bG[:, None] + r * np.vstack([np.cos(t), np.sin(t)]))
    a1.fill(EG[0], EG[1], color=lm.ACCENT, alpha=0.9, zorder=3)
    v2 = Vt[1] * np.sign(Vt[1, 1])
    tip = 1 + (r / s[1]) * v2
    a1.plot(E[0], E[1], color=lm.WARN, lw=0.9, zorder=2)
    lm.annotate(a1, "", tip, (0.05, 0.82), color=lm.CORAL)
    a1.text(-0.42, 0.78, rf"$\kappa \approx {s[0] / s[1]:.0f}$: stretches" "\n"
            rf"$0.1/\sigma_2 \approx {r / s[1]:.1f}$ along $\mathbf{{v}}_2$",
            color=lm.CORAL, fontsize=7.5, va="top")
    lm.annotate(a1, r"$\kappa = 1$: a disc of" "\n" r"radius $\approx 0.09$", (1.07, 1.06),
                (1.45, 1.7), color=lm.ACCENT)
    a1.set_title(r"(b) every $\mathbf{x}$ within $0.1$ of fitting", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_condition")
    print("kappa A", s[0] / s[1], "sigma", s, "v2", v2, "kappa G", np.linalg.cond(G),
          "sv G", np.linalg.svd(G, compute_uv=False), "half-len", r / s[1])
    nb = np.array([0, 0.2]); bb = np.array([2, 2.2])
    print("rel nudge", np.linalg.norm(nb) / np.linalg.norm(bb), "amp", 1 / (np.linalg.norm(nb) / np.linalg.norm(bb)))


def fig_digits():
    t = np.linspace(0, 1, 100)
    eps = np.finfo(float).eps
    rows = []
    for d in range(1, 16):
        V = np.vander(t, d + 1, increasing=True)
        c = np.ones(d + 1)
        y = V @ c
        k = np.linalg.cond(V)
        cn = np.linalg.solve(V.T @ V, V.T @ y)
        cl = np.linalg.lstsq(V, y, rcond=None)[0]
        rows.append((d, k, np.linalg.norm(cn - c) / np.linalg.norm(c),
                     np.linalg.norm(cl - c) / np.linalg.norm(c)))
    rows = np.array(rows)
    fig, ax = lm.figure("text", aspect=0.5)
    kk = np.logspace(0, 11.5, 50)
    ax.loglog(kk, kk * eps, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.loglog(kk, kk ** 2 * eps, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.loglog(rows[:, 1], rows[:, 2], "o-", color=lm.CORAL, ms=3.5, lw=1.3)
    ax.loglog(rows[:, 1], rows[:, 3], "o-", color=lm.ACCENT, ms=3.5, lw=1.3)
    ax.text(2.5e5, 1.2e-2, r"normal equations $\mathbf{A}^{\mathsf{T}}\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^{\mathsf{T}}\mathbf{b}$",
            color=lm.CORAL, fontsize=8, ha="right")
    ax.text(3e5, 3e-13, r"SVD-based solver (lstsq)", color=lm.ACCENT, fontsize=8)
    ax.text(3e3, 2.2e-5, r"$\kappa^2\varepsilon$", color=lm.GRAY, fontsize=8)
    ax.text(2e6, 4e-9, r"$\kappa\,\varepsilon$", color=lm.GRAY, fontsize=8)
    ax.axhline(1, color=FAINT, lw=0.8, zorder=0)
    ax.text(1.3, 1.6, "100% error: no correct digits left", fontsize=7, color="#8A9099")
    ax.set_ylim(1e-17, 1e2); ax.set_xlim(1, 3e11)
    ax.set_xlabel(r"condition number $\kappa(\mathbf{A})$", fontsize=8)
    ax.set_ylabel("relative error in fitted coefficients", fontsize=8)
    lm.save(fig, __file__, "ch06_digits")
    print(np.array2string(rows, precision=2))


if __name__ == "__main__":
    fig_condition()
    fig_digits()
