"""Chapter 6: MAP estimation.
Figures:
  ch06_estimates_vs_n - MLE and two MAP estimates of a coin's bias as
                        simulated flips (true theta = 0.3) arrive.
  ch06_map_ridge      - MAP with a Gaussian prior = ridge regression:
                        (a) 1-D: data loss + penalty = total, (b) 2-D:
                        likelihood ellipses, prior circles, MAP path.
Synthetic data, seeded; all estimates computed exactly."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)


def fig_estimates_vs_n():
    rng = np.random.default_rng(16)
    theta = 0.3
    flips = (rng.random(200) < theta).astype(int)
    flips[:3] = [1, 1, 0]
    n = np.arange(1, len(flips) + 1)
    k = np.cumsum(flips)
    mle = k / n
    map2 = (k + 1) / (n + 2)
    map10 = (k + 9) / (n + 18)
    fig, ax = lm.figure("text", aspect=0.5)
    ax.axhline(theta, color="#444444", lw=0.8, ls=(0, (4, 2)))
    ax.text(1.12, theta - 0.035, r"true $\theta=0.3$", fontsize=7.5, ha="left", va="top", color="#444444")
    ax.plot(n, mle, color=lm.BLUE, lw=1.3, drawstyle="steps-post")
    ax.plot(n, map2, color=A, lw=1.4, drawstyle="steps-post")
    ax.plot(n, map10, color=lm.CORAL, lw=1.4, drawstyle="steps-post")
    ax.set_xscale("log")
    ax.set_xlim(1, 200); ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("number of flips seen, $N$"); ax.set_ylabel(r"estimate of $\theta$")
    ax.text(1.12, 0.93, "MLE $k/N$", color=lm.BLUE, fontsize=7.5, va="top")
    lm.annotate(ax, r"MAP, Beta$(2,2)$ prior: $(k+1)/(N+2)$", xy=(1.5, 0.667), xytext=(7, 0.88), color=A)
    lm.annotate(ax, r"MAP, Beta$(10,10)$ prior: $(k+9)/(N+18)$", xy=(25, 0.36), xytext=(17, 0.66), color=lm.CORAL)
    lm.annotate(ax, "all three agree once\nthe data dominate", xy=(150, 0.31), xytext=(60, 0.08), color="#444444")
    # flips as a strip
    hx = n[flips == 1]
    lm.save(fig, __file__, "ch06_estimates_vs_n")
    for N in [1, 2, 3, 10, 50, 200]:
        print(N, k[N - 1], mle[N - 1], map2[N - 1], map10[N - 1])


def fig_map_ridge():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7),
                                   gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.3))
    # (a) one weight: data loss (w - 2)^2 * a, penalty lam w^2
    w = np.linspace(-1.2, 3.6, 400)
    a, w_mle, lam = 1.0, 2.4, 0.6
    data = a * (w - w_mle) ** 2
    pen = lam * w ** 2
    tot = data + pen
    w_map = a * w_mle / (a + lam)
    ax1.plot(w, data, color=lm.BLUE, lw=1.3)
    ax1.plot(w, pen, color=lm.GOLD, lw=1.3)
    ax1.plot(w, tot, color=A, lw=1.8)
    ax1.scatter([w_mle], [0], color=lm.BLUE, s=18, zorder=5, clip_on=False)
    ax1.scatter([w_map], [tot.min()], color=A, s=22, zorder=5)
    ax1.scatter([0], [0], color=lm.GOLD, s=18, zorder=5, clip_on=False)
    for wv, c in [(w_mle, lm.BLUE), (w_map, A)]:
        ax1.plot([wv, wv], [0, 3.9], color=c, lw=0.6, ls=(0, (2, 2)))
    ax1.annotate("", xy=(w_map, 3.7), xytext=(w_mle, 3.7),
                 arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8))
    ax1.text((w_map + w_mle) / 2, 3.95, "shrunk", fontsize=7.5, ha="center", color="#444444")
    ax1.text(3.55, 1.0, "data term\n$-\\log p(\\mathcal{D}\\mid w)$", color=lm.BLUE, fontsize=7.5, ha="right")
    ax1.text(-1.15, 2.2, "penalty\n$-\\log p(w)$", color=lm.GOLD, fontsize=7.5)
    ax1.text(0.15, 5.0, "total $=-\\log$ posterior", color=A, fontsize=7.5)
    ax1.set_ylim(0, 6.5); ax1.set_xlim(-1.2, 3.6)
    ax1.set_xlabel("weight $w$", labelpad=1); ax1.set_ylabel("loss (up to constants)", labelpad=1)
    ax1.set_title("(a) one weight", fontsize=8.5, loc="left")
    # (b) two weights
    rng = np.random.default_rng(2)
    N = 8
    x1 = rng.normal(0, 1, N)
    x2 = 0.85 * x1 + 0.4 * rng.normal(0, 1, N)
    X = np.column_stack([x1, x2])
    w_true = np.array([1.2, 1.6])
    y = X @ w_true + rng.normal(0, 0.6, N)
    G = X.T @ X
    wm = np.linalg.solve(G, X.T @ y)
    g1 = np.linspace(-1.0, 4.0, 300); g2 = np.linspace(-1.5, 3.5, 300)
    W1, W2 = np.meshgrid(g1, g2)
    Wf = np.stack([W1.ravel(), W2.ravel()], 1)
    R = ((y[None, :] - Wf @ X.T) ** 2).sum(1).reshape(W1.shape)
    Rmin = ((y - X @ wm) ** 2).sum()
    ax2.contour(W1, W2, R - Rmin, levels=[0.25, 1, 2.25, 4, 6.25, 9], colors=lm.BLUE, linewidths=0.8)
    ax2.contour(W1, W2, np.sqrt(W1 ** 2 + W2 ** 2), levels=[0.5, 1, 1.5, 2, 2.5], colors=lm.GOLD,
                linewidths=0.8, linestyles="solid")
    lams = np.concatenate([[0], np.logspace(-2, 3, 200)])
    path = np.array([np.linalg.solve(G + l * np.eye(2), X.T @ y) for l in lams])
    ax2.plot(path[:, 0], path[:, 1], color=A, lw=1.8)
    lam0 = 3.0
    wl = np.linalg.solve(G + lam0 * np.eye(2), X.T @ y)
    ax2.scatter([wm[0]], [wm[1]], color=lm.BLUE, s=22, zorder=5, edgecolor="white", lw=0.5)
    ax2.scatter([wl[0]], [wl[1]], color=A, s=28, zorder=5, edgecolor="white", lw=0.5)
    ax2.scatter([0], [0], color=lm.GOLD, s=18, zorder=5)
    lm.annotate(ax2, "MLE ($\\lambda=0$)", xy=tuple(wm), xytext=(wm[0] + 0.3, wm[1] + 1.1), color=lm.BLUE, bbox=BOX)
    lm.annotate(ax2, f"MAP ($\\lambda={lam0:g}$)", xy=tuple(wl), xytext=(-0.85, 2.95), color=A, bbox=BOX)
    ax2.text(0.1, -0.4, "prior mean", fontsize=7.5, color=lm.GOLD, bbox=BOX)
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.0, 4.0); ax2.set_ylim(-1.5, 3.5)
    ax2.set_xlabel("$w_1$", labelpad=1); ax2.set_ylabel("$w_2$", labelpad=1)
    ax2.set_title("(b) two weights: MAP path as $\\lambda$ grows", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_map_ridge")
    print("wm", wm, "wl", wl)


if __name__ == "__main__":
    fig_estimates_vs_n()
    fig_map_ridge()
