"""Chapter 5: Bayes' theorem on a handful of hypotheses, and on a grid.
Figures:
  ch05_three_coins  prior x likelihood = unnormalized -> posterior for three
                    coins (fair, biased 0.8, two-headed) after HHHHH
  ch05_grid         grid approximation of a coin's bias with a triangular
                    prior and 7 heads in 10 flips: 11 vs 1001 grid points
Colour convention for the whole chapter: prior grey, likelihood blue
(dashed), posterior = volume accent (green).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_three_coins():
    prior = np.array([0.8, 0.1, 0.1])
    theta = np.array([0.5, 0.8, 1.0])
    lik = theta ** 5
    un = prior * lik
    post = un / un.sum()
    labels = ["fair\n$\\theta=0.5$", "biased\n$\\theta=0.8$", "2-headed\n$\\theta=1$"]
    panels = [
        (prior, lm.GRAY, "(a) prior $P(H_i)$", "{:.1f}"),
        (lik, lm.BLUE, "(b) likelihood $P(D\\mid H_i)$", "{:.3f}"),
        (un, lm.PURPLE, "(c) prior $\\times$ likelihood", "{:.3f}"),
        (post, A, "(d) posterior $P(H_i\\mid D)$", "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.15))
    x = np.arange(3)
    for ax, (vals, c, title, fmt) in zip(axes, panels):
        ax.bar(x, vals, width=0.62, color=c, alpha=0.85, edgecolor="none")
        top = 1.12 if vals.max() > 0.5 else (0.13 if vals.max() < 0.12 else vals.max() * 1.25)
        for xi, v in zip(x, vals):
            s = fmt.format(v)
            if s.startswith("1.000"):
                s = "1"
            ax.text(xi, v + top * 0.025, s, ha="center", va="bottom", fontsize=7.5, color=lm.INK)
        ax.set_ylim(0, top)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=8.2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[2].text(1.0, 0.118, "sums to $P(D)=0.158$", ha="center", fontsize=7.2, color=lm.PURPLE)
    fig.tight_layout(w_pad=2.2)
    # operators between panels
    for i, sym in enumerate(["$\\times$", "$=$", "$\\div\\,0.158$"]):
        b0 = axes[i].get_position(); b1 = axes[i + 1].get_position()
        xm = (b0.x1 + b1.x0) / 2
        fig.text(xm, 0.55, sym, ha="center", va="center", fontsize=11 if i < 2 else 8.5,
                 color=lm.INK)
    lm.save(fig, __file__, "ch05_three_coins")


def fig_grid():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45))
    # (a) coarse grid
    ax = axes[0]
    t = np.linspace(0, 1, 11)
    pr = np.minimum(t, 1 - t); pr = pr / pr.sum()
    lik = t ** 7 * (1 - t) ** 3
    po = pr * lik; po = po / po.sum()
    w = 0.036
    ax.bar(t - w / 2, pr, width=w, color=lm.GRAY, alpha=0.7, label="prior")
    ax.bar(t + w / 2, po, width=w, color=A, alpha=0.9, label="posterior")
    tt = np.linspace(0, 1, 300)
    ll = tt ** 7 * (1 - tt) ** 3
    ax.plot(tt, ll / ll.max() * po.max(), "--", color=lm.BLUE, lw=1.2)
    ax.text(0.0, 0.315, "prior", color=lm.GRAY, fontsize=7.5)
    ax.text(0.0, 0.29, "posterior", color=A, fontsize=7.5)
    ax.text(0.0, 0.265, "likelihood (rescaled)", color=lm.BLUE, fontsize=7.5)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(0, 0.34)
    ax.set_xlabel(r"bias $\theta$")
    ax.set_ylabel("probability")
    ax.set_title("(a) 11 hypotheses: $\\theta = 0, 0.1, \\dots, 1$", loc="left", fontsize=8.2)
    # (b) fine grid
    ax = axes[1]
    t = np.linspace(0, 1, 1001); d = t[1] - t[0]
    pr = np.minimum(t, 1 - t); pr = pr / (pr.sum() * d)
    lik = t ** 7 * (1 - t) ** 3
    po = pr * lik; po = po / (po.sum() * d)
    lik_n = lik / (lik.sum() * d)
    ax.fill_between(t, pr, color=lm.GRAY, alpha=0.15, lw=0)
    ax.plot(t, pr, color=lm.GRAY, lw=1.5)
    ax.plot(t, lik_n, "--", color=lm.BLUE, lw=1.3)
    ax.fill_between(t, po, color=A, alpha=0.18, lw=0)
    ax.plot(t, po, color=A, lw=2.0)
    mean = (t * po).sum() * d
    ax.axvline(mean, color=A, lw=0.8, ls=":")
    ax.text(0.02, 2.15, "triangular\nprior", color=lm.GRAY, fontsize=7.5)
    ax.text(0.80, 2.95, "likelihood\n(rescaled)", color=lm.BLUE, fontsize=7.5)
    lm.annotate(ax, f"posterior\nmean {mean:.3f}", xy=(0.56, 2.6), xytext=(0.2, 3.0), color=A)
    ax.set_xlim(0, 1); ax.set_ylim(0, 3.6)
    ax.set_xlabel(r"bias $\theta$")
    ax.set_ylabel("density")
    ax.set_title("(b) 1001 hypotheses: almost a continuum", loc="left", fontsize=8.2)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch05_grid")


if __name__ == "__main__":
    fig_three_coins()
    fig_grid()
