"""Chapter 7: why EM climbs. Data: the six points 1, 2, 4, 7, 9, 10.
Model: two components, equal weights, shared variance 4, mu_1 = 2 held fixed;
only theta = mu_2 is learned, so everything can be drawn in one dimension.
ch07_elbo: (a) the log-likelihood l(mu_2) and the lower bounds L(q_t, mu_2)
    built at mu_2^(t) = 3, 6.42, 7.88 by the E-step: each touches l at its
    own mu_2^(t), and its maximum (the M-step) is the next mu_2^(t+1).
    (b) the decomposition l = L + KL through one E-step and one M-step.
All curves computed exactly."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")
x = np.array([1, 2, 4, 7, 9, 10.])
MU1, V = 2.0, 4.0


def lN(x, m, v):
    return -0.5 * np.log(2 * np.pi * v) - (x - m) ** 2 / (2 * v)


def joint(mu2):
    return np.log(0.5) + lN(x[:, None], np.array([MU1, mu2]), V)        # (6, 2)


def ll(mu2):
    a = joint(mu2)
    return np.logaddexp(a[:, 0], a[:, 1]).sum()


def resp(mu2):
    a = joint(mu2)
    return np.exp(a - np.logaddexp(a[:, 0], a[:, 1])[:, None])


def bound(mu2, R):
    return (R * joint(mu2)).sum() - (R * np.log(np.clip(R, 1e-300, None))).sum()


def fig_elbo():
    its = [3.0]
    for _ in range(3):
        R = resp(its[-1]); its.append((R[:, 1] * x).sum() / R[:, 1].sum())
    print("mu2 iterates:", np.round(its, 3), " l:", [round(ll(m), 3) for m in its])
    g = np.linspace(-1.0, 13.0, 600)
    L = np.array([ll(m) for m in g])
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                            gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.3))
    ax = axs[0]
    ax.plot(g, L, color=lm.INK, lw=1.8, zorder=4)
    shades = [0.55, 1.0]
    for t in range(2):
        R = resp(its[t])
        B = np.array([bound(m, R) for m in g])
        ax.plot(g, B, color=lm.ACCENT, lw=1.3, alpha=shades[t], zorder=3)
        ax.plot(its[t], ll(its[t]), "o", ms=4.5, color=lm.INK, zorder=6)
        bm = bound(its[t + 1], R)
        ax.plot(its[t + 1], bm, "o", ms=4.5, mfc="white", mec=lm.ACCENT, mew=1.2, zorder=6)
        ax.annotate("", xy=(its[t + 1], ll(its[t + 1]) - 0.25), xytext=(its[t + 1], bm + 0.15),
                    arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9, shrinkA=1, shrinkB=1), zorder=7)
        ax.plot([its[t]] * 2, [-31, ll(its[t])], color="#999999", lw=0.5, ls=":", zorder=1)
        print(f"t={t}: bound max {bm:.3f} at {its[t+1]:.3f}; l there {ll(its[t+1]):.3f}")
    ax.plot(its[2], ll(its[2]), "o", ms=4.5, color=lm.INK, zorder=6)
    ax.plot([its[2]] * 2, [-31, ll(its[2])], color="#999999", lw=0.5, ls=":", zorder=1)
    ax.set_ylim(-31, -13.2); ax.set_xlim(-0.5, 12.5)
    ax.set_yticks([-30, -25, -20, -15])
    ax.set_xlabel("$\\theta = \\mu_2$", labelpad=1)
    ax.set_ylabel("nats", labelpad=1)
    ax.text(3.75, -18.7, "$\\ell(\\theta)$", fontsize=9, color=lm.INK)
    ax.text(4.9, -24.4, "$\\mathrm{ELBO}(q_0, \\theta)$", fontsize=8, color=lm.ACCENT,
            alpha=0.62, ha="center", zorder=5,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
    lm.annotate(ax, "$\\mathrm{ELBO}(q_1, \\theta)$", (10.7, bound(10.7, resp(its[1]))), (9.2, -13.9),
                color=lm.ACCENT)
    lm.annotate(ax, "E-step: bound\ntouches at $\\theta^{(0)}$", (its[0], ll(its[0])), (-0.3, -18.2), color=lm.INK)
    ax.annotate("M-step: jump to\nthe bound's top", xy=(its[1] + 0.12, bound(its[1], resp(its[0])) - 0.3),
                xytext=(6.75, -23.0), fontsize=7.3, color=lm.ACCENT, va="top", ha="left", zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=0.8, shrinkA=1, shrinkB=2))
    for t, lab in enumerate(["$\\theta^{(0)}$", "$\\theta^{(1)}$", "$\\theta^{(2)}$"]):
        ax.text(its[t] + (0.12 if t < 2 else 0.15), -30.8 if t == 0 else -27.9 - 1.1 * t, lab, fontsize=7.5, color="#555555")
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.set_title("(a) each E-step builds a bound; each M-step climbs it", fontsize=8.5, loc="left", pad=3)
    # (b) the ladder: l = L + KL
    ax = axs[1]
    q0, q1 = resp(its[0]), resp(its[1])
    states = [("E-step\n$q_0, \\theta^{(0)}$", ll(its[0]), bound(its[0], q0)),
              ("M-step\n$q_0, \\theta^{(1)}$", ll(its[1]), bound(its[1], q0)),
              ("E-step\n$q_1, \\theta^{(1)}$", ll(its[1]), bound(its[1], q1)),
              ("M-step\n$q_1, \\theta^{(2)}$", ll(its[2]), bound(its[2], q1))]
    base = -26.0
    for i, (nm, l_, b_) in enumerate(states):
        ax.bar(i, b_ - base, bottom=base, width=0.56, color=lm.ACCENT, alpha=0.75, lw=0)
        if l_ - b_ > 1e-6:
            ax.bar(i, l_ - b_, bottom=b_, width=0.56, color=lm.GOLD, alpha=0.85, lw=0)
        ax.plot([i - 0.34, i + 0.34], [l_, l_], color=lm.INK, lw=1.4)
        print(f"{nm.split()[0]}: l = {l_:.3f}, L = {b_:.3f}, KL = {l_-b_:.3f}")
    ax.set_xticks(range(4)); ax.set_xticklabels([s[0] for s in states], fontsize=7)
    ax.set_ylim(base, -13.5)
    ax.set_yticks([-25, -20, -15])
    ax.text(1.0, -23.0, "ELBO", color="white", ha="center", fontsize=7.5, rotation=90, va="center")
    ax.text(1.0, -15.25, "KL", color=lm.INK, ha="center", fontsize=7.5)
    ax.text(-0.42, ll(its[0]) + 0.35, "$\\ell$", fontsize=8.5, color=lm.INK)
    ax.set_title("(b) $\\ell = \\mathrm{ELBO} + \\mathrm{KL}$", fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch07_elbo")


if __name__ == "__main__":
    fig_elbo()
