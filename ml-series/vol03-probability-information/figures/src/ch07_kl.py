"""Chapter 7: KL divergence and maximum entropy.
Figures:
  ch07_kl_asym  - fitting one Gaussian q to a two-humped p by minimizing
                  (a) forward KL(p||q): covers both humps (moment matching);
                  (b) reverse KL(q||p): locks onto one hump;
                  (c) a correlated 2D Gaussian approximated by an
                  axis-aligned one, under each direction (closed forms).
  ch07_maxent   - three densities with the same variance (uniform, Laplace,
                  Gaussian) and their differential entropies.
  ch07_fisher_kl - (margin) KL between Bernoullis near theta0 = 0.3,
                  both directions, against the quadratic I(theta0) d^2 / 2.
All fits are computed by numerical integration and optimization."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT

X = np.linspace(-9, 9, 6001)
DX = X[1] - X[0]
P = 0.5 * stats.norm.pdf(X, -2, 0.7) + 0.5 * stats.norm.pdf(X, 2, 0.7)


def kl(a, b):
    m = a > 1e-300
    return float(np.sum(a[m] * (np.log(a[m]) - np.log(np.maximum(b[m], 1e-300)))) * DX)


def fit(direction, x0):
    def obj(v):
        q = stats.norm.pdf(X, v[0], np.exp(v[1]))
        return kl(P, q) if direction == "fwd" else kl(q, P)
    r = optimize.minimize(obj, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000))
    return r.x[0], np.exp(r.x[1]), r.fun


def fig_kl_asym():
    mf, sf, kf = fit("fwd", [0.3, 0.0])
    mr, sr, kr = fit("rev", [1.5, -0.3])
    mr2, sr2, kr2 = fit("rev", [-1.5, -0.3])
    qf = stats.norm.pdf(X, mf, sf); qr = stats.norm.pdf(X, mr, sr); qr2 = stats.norm.pdf(X, mr2, sr2)
    print("fwd", mf, sf, kf, "rev(q_f||p)", kl(qf, P))
    print("rev", mr, sr, kr, "fwd(p||q_r)", kl(P, qr), "rev2", mr2, sr2, kr2)
    print("rev at broad (0, sf)", kl(qf, P))
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.78], wspace=0.28)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, q, name, c in [(axs[0], qf, "fwd", lm.CORAL), (axs[1], qr, "rev", lm.BLUE)]:
        ax.fill_between(X, 0, P, color=A, alpha=0.18, lw=0)
        ax.plot(X, P, color=A, lw=1.4)
        ax.plot(X, q, color=c, lw=1.8)
        ax.set_xlim(-5.5, 5.5); ax.set_ylim(0, 0.62)
        ax.set_yticks([]); ax.set_xticks([-4, -2, 0, 2, 4])
        ax.spines["left"].set_visible(False)
        ax.text(-4.3, 0.17, "$p$", color=A, fontsize=9)
    axs[1].plot(X, qr2, color=lm.BLUE, lw=1.0, ls=(0, (3, 2)), alpha=0.8)
    axs[0].text(2.3, 0.33, "$q$ spreads to\ncover both humps", color=lm.CORAL, fontsize=7.6, ha="left")
    axs[0].annotate("", xy=(0.0, 0.09), xytext=(0.0, 0.29),
                    arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.7))
    axs[0].text(0.0, 0.31, "mass where\n$p$ has little", fontsize=7, color="#666666", ha="center")
    axs[1].text(2.95, 0.5, "$q$ hugs\none hump", color=lm.BLUE, fontsize=7.6, ha="left")
    axs[1].text(3.2, 0.24, "dashed: the\nmirror image,\nequally good", color=lm.BLUE, fontsize=7,
                alpha=0.9)
    axs[0].set_title("(a) minimize " + r"$D_{\mathrm{KL}}(p\,\|\,q)$" + "\nmass-covering", fontsize=8.3, loc="left")
    axs[1].set_title("(b) minimize " + r"$D_{\mathrm{KL}}(q\,\|\,p)$" + "\nmode-seeking", fontsize=8.3, loc="left")
    # (c) 2D
    ax = axs[2]
    S = np.array([[1, 0.9], [0.9, 1]])
    Lam = np.linalg.inv(S)
    t = np.linspace(0, 2 * np.pi, 300)
    circ = np.stack([np.cos(t), np.sin(t)])
    r = 2.0
    w, V = np.linalg.eigh(S)
    ell = V @ np.diag(np.sqrt(w)) @ circ * r
    ax.fill(ell[0], ell[1], color=A, alpha=0.18, lw=0)
    ax.plot(ell[0], ell[1], color=A, lw=1.4)
    sf2 = np.sqrt(np.diag(S)); sr2_ = 1 / np.sqrt(np.diag(Lam))
    ax.plot(r * sf2[0] * circ[0], r * sf2[1] * circ[1], color=lm.CORAL, lw=1.6)
    ax.plot(r * sr2_[0] * circ[0], r * sr2_[1] * circ[1], color=lm.BLUE, lw=1.6)
    ax.set_aspect("equal"); ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.text(1.2, -1.95, r"$p$", color=A, fontsize=9)
    ax.text(-2.35, 2.05, r"fwd", color=lm.CORAL, fontsize=7.6)
    ax.text(0.85, -1.0, r"rev", color=lm.BLUE, fontsize=7.6)
    ax.set_title("(c) the same in 2D,\naxis-aligned $q$", fontsize=8.3, loc="left")
    lm.save(fig, __file__, "ch07_kl_asym")
    print("2D fwd sd", sf2, "rev sd", sr2_)


def fig_maxent():
    x = np.linspace(-4.2, 4.2, 1201)
    s = 1.0
    a = np.sqrt(3) * s
    b = s / np.sqrt(2)
    dens = [
        ("uniform", np.where(np.abs(x) <= a, 1 / (2 * a), 0.0), np.log2(2 * a), lm.GOLD),
        ("Laplace", np.exp(-np.abs(x) / b) / (2 * b), np.log2(2 * np.e * b), lm.PURPLE),
        ("Gaussian", stats.norm.pdf(x, 0, s), 0.5 * np.log2(2 * np.pi * np.e * s ** 2), A),
    ]
    fig, ax = lm.figure("text", aspect=0.45)
    for name, d, h, c in dens:
        lw = 2.2 if name == "Gaussian" else 1.4
        ax.plot(x, d, color=c, lw=lw)
    ax.text(1.85, 0.33, "uniform\n$h = %.2f$ bits" % dens[0][2], color=lm.GOLD, fontsize=7.8)
    ax.text(0.42, 0.66, "Laplace  $h = %.2f$ bits" % dens[1][2], color=lm.PURPLE, fontsize=7.8)
    ax.text(2.05, 0.15, "Gaussian $h = %.2f$ bits\n(the largest possible)" % dens[2][2], color=A, fontsize=7.8)
    ax.set_xlim(-4.2, 4.2); ax.set_ylim(0, 0.75)
    ax.set_xlabel("$x$"); ax.set_yticks([0, 0.25, 0.5])
    ax.set_ylabel("density")
    lm.save(fig, __file__, "ch07_maxent")
    for name, d, h, c in dens:
        num = -np.sum(np.where(d > 0, d * np.log2(np.where(d > 0, d, 1)), 0)) * (x[1] - x[0])
        var = np.sum(d * x ** 2) * (x[1] - x[0])
        print(name, h, num, "var", var)


def fig_fisher_kl():
    t0 = 0.3
    t = np.linspace(0.02, 0.75, 400)
    def klb(a, b):
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    I = 1 / (t0 * (1 - t0))
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.6))
    ax.plot(t, 0.5 * I * (t - t0) ** 2, color="#555555", lw=1.0, ls=(0, (3, 2)))
    ax.plot(t, klb(t0, t), color=lm.CORAL, lw=1.4)
    ax.plot(t, klb(t, t0), color=lm.BLUE, lw=1.4)
    ax.set_xlim(0, 0.75); ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.3, 0.6]); ax.set_yticks([0, 0.4, 0.8])
    ax.tick_params(labelsize=7)
    ax.set_xlabel(r"$\theta$", fontsize=7.5, labelpad=0)
    ax.text(0.06, 0.70, r"$D(p_{\theta_0}\|\,p_\theta)$", fontsize=7.5, color=lm.CORAL)
    ax.text(0.36, 0.56, r"$D(p_\theta\|\,p_{\theta_0})$", fontsize=7.5, color=lm.BLUE)
    lm.save(fig, __file__, "ch07_fisher_kl")


if __name__ == "__main__":
    fig_kl_asym()
    fig_maxent()
    fig_fisher_kl()
