"""Chapter 7: Gaussian mixtures in two dimensions.
Data (synthetic, seeded): two long parallel clouds (shared covariance with
correlation 0.95) and one small tight cloud, 265 points in all.
ch07_kmeans_vs_gmm: (a) the best of 30 k-means++ runs (K = 3) slices across
    the long clouds; (b) a Gaussian mixture fitted by EM recovers them;
    ellipses at 1 and 2 standard deviations.
ch07_em_steps: EM from a poor start (three means, identity covariances);
    points coloured by blending the three colours by responsibility; final
    panel: the log-likelihood after every iteration (never decreases)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch07_lib as L

lm.setup(accent="A93226")
COLS = [lm.BLUE, lm.CORAL, lm.GREEN]
LIM = ((-4.6, 6.4), (-5.0, 4.2))


def data():
    rng = np.random.default_rng(5)
    c = 0.95
    S = np.array([[2.0, c * np.sqrt(2 * 1.3)], [c * np.sqrt(2 * 1.3), 1.3]])
    A = rng.multivariate_normal([0, 0], S, 120)
    B = rng.multivariate_normal([2.0, -1.3], S, 120)
    C = rng.multivariate_normal([4.4, 2.4], 0.06 * np.eye(2), 25)
    return np.vstack([A, B, C])


def style(ax, title):
    ax.set_xlim(*LIM[0]); ax.set_ylim(*LIM[1]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=8.5, loc="left", pad=3)


def order_by(mu):
    """Relabel components so colours are stable: tight cluster last, then by x."""
    return np.argsort(mu[:, 1] - 0.0 * mu[:, 0])


def fig_compare(X):
    rng = np.random.default_rng(0)
    best = None
    for _ in range(30):
        C, z, J = L.kmeans(X, L.kmeanspp_init(X, 3, rng))
        if best is None or J < best[2]:
            best = (C, z, J)
    C, z, J = best
    h = L.em_history(X, C, np.array([np.eye(2)] * 3), np.ones(3) / 3, 300)
    H = h[-1]
    print(f"k-means J = {J:.1f};  GMM log-lik = {H['ll']:.1f}, pi = {H['pi'].round(3)}")
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.2), gridspec_kw=dict(wspace=0.06))
    oc = np.argsort(C[:, 1]); rc = np.empty(3, int); rc[oc] = np.arange(3)
    from ch07_kmeans import voronoi
    voronoi(axs[0], C[oc], LIM, [COLS[0], COLS[1], COLS[2]])
    axs[0].scatter(X[:, 0], X[:, 1], s=5, c=[COLS[rc[k]] for k in z], lw=0, zorder=2)
    for k in range(3):
        axs[0].scatter(*C[k], s=55, marker="X", color=COLS[rc[k]], edgecolor="white", lw=0.8, zorder=5)
    style(axs[0], "(a) k-means, $K = 3$")
    om = np.argsort(H["mu"][:, 1]); rm = np.empty(3, int); rm[om] = np.arange(3)
    cols_pt = L.blend(H["R"][:, om], COLS)
    axs[1].scatter(X[:, 0], X[:, 1], s=5, c=cols_pt, lw=0, zorder=2)
    for k in range(3):
        for s_ in (1, 2):
            L.ellipse(axs[1], H["mu"][k], H["S"][k], s_, COLS[rm[k]], lw=1.1 if s_ == 1 else 0.7)
        axs[1].plot(*H["mu"][k], marker="+", ms=7, mew=1.4, color=COLS[rm[k]], zorder=5)
    style(axs[1], "(b) Gaussian mixture, $K = 3$")
    lm.save(fig, __file__, "ch07_kmeans_vs_gmm")


def fig_em(X):
    mu0 = np.array([[-2.0, 0.5], [0.5, 1.5], [3.0, -1.5]])
    h = L.em_history(X, mu0, np.array([np.eye(2)] * 3), np.ones(3) / 3, 120)
    lls = np.array([s["ll"] for s in h])
    conv = int(np.argmax(np.abs(np.diff(lls)) < 1e-3)) + 1
    print("log-lik:", lls[[0, 1, 2, 3, 5, 10, 20, 40]].round(1), "converged ~", conv)
    om = np.argsort(h[-1]["mu"][:, 1])          # final ordering defines the colours
    rm = np.empty(3, int); rm[om] = np.arange(3)
    shown = [0, 1, 3, 8, conv]
    fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.7),
                            gridspec_kw=dict(wspace=0.06, hspace=0.2))
    axs = axs.ravel()
    for ax, t, lab in zip(axs, shown, "abcde"):
        s = h[t]
        if t == 0:
            ax.scatter(X[:, 0], X[:, 1], s=5, color="#9a9a9a", lw=0, zorder=2)
        else:
            ax.scatter(X[:, 0], X[:, 1], s=5, c=L.blend(s["R"][:, om], COLS), lw=0, zorder=2)
        for k in range(3):
            for sd in (1, 2):
                L.ellipse(ax, s["mu"][k], s["S"][k], sd, COLS[rm[k]], lw=1.1 if sd == 1 else 0.7)
            ax.plot(*s["mu"][k], marker="+", ms=7, mew=1.4, color=COLS[rm[k]], zorder=5)
        nm = "start" if t == 0 else (f"iteration {t}" if t != conv else f"iteration {t}: converged")
        style(ax, f"({lab}) {nm}")
    ax = axs[5]
    it = np.arange(len(lls))
    ax.plot(it[:conv + 6], lls[:conv + 6], color=lm.ACCENT, lw=1.4)
    ax.scatter(np.array(shown[1:]), lls[shown[1:]], s=14, color=lm.ACCENT, zorder=3)
    for t, lab in zip(shown[1:], "bcde"):
        ax.text(t + 0.5, lls[t] - 9, f"({lab})", fontsize=7, color="#555555")
    ax.set_ylim(-880, -735)
    ax.annotate(f"(a) start: ${lls[0]:.0f}$", xy=(0.2, -879), xytext=(9, -866), fontsize=7, color="#555555",
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.7))
    ax.set_xlabel("iteration", labelpad=1)
    ax.set_ylabel("log-likelihood", labelpad=1)
    ax.set_title("(f) log-likelihood never falls", fontsize=8.5, loc="left", pad=3)
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.07, pos.y0 + 0.045, pos.width - 0.075, pos.height - 0.075])
    lm.save(fig, __file__, "ch07_em_steps")


if __name__ == "__main__":
    X = data()
    fig_compare(X)
    fig_em(X)
