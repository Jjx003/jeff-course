"""Chapter 5: learning one observation at a time.
Figures:
  ch05_strips   Beta posterior for a coin's bias after n = 0, 1, 2, ... flips
                (true bias 0.7, uniform prior), small multiples
  ch05_priors   three different priors fed the same 1000 flips: posterior
                means and 95% credible bands converge
  ch05_gauss    sequential Gaussian updating of a car's position from three
                noisy GPS readings (prior N(100, 20^2), noise sd 10)
  ch05_cromwell (margin) zero vs small prior mass above 0.5, after 70 heads
                in 100 flips (Cromwell's rule)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
TRUE = 0.7
rng = np.random.default_rng(5)
FLIPS = (rng.random(1000) < TRUE).astype(int)


def fig_strips():
    ns = [0, 1, 2, 3, 4, 5, 10, 25, 100, 400]
    fig, axes = plt.subplots(2, 5, figsize=(lm.WIDTHS["wide"], 3.05))
    th = np.linspace(0, 1, 600)
    prev = None
    for ax, n in zip(axes.flat, ns):
        h = FLIPS[:n].sum(); t = n - h
        y = stats.beta.pdf(th, 1 + h, 1 + t)
        if prev is not None:
            ax.plot(th, prev, color=lm.GRAY, lw=1.0, ls="--")
        ax.fill_between(th, y, color=A, alpha=0.2, lw=0)
        ax.plot(th, y, color=A, lw=1.6)
        ax.axvline(TRUE, color=lm.CORAL, lw=1.0, ls=(0, (1.5, 1.5)))
        top = max(y.max(), 1.0 if prev is None else prev.max(), 1.0) * 1.18
        ax.set_ylim(0, top)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", ".5", "1"], fontsize=7)
        if n == 0:
            lab = "$n=0$: no data"
        elif n <= 5:
            seq = "".join("H" if f else "T" for f in FLIPS[:n])
            lab = f"$n={n}$: {seq}"
        else:
            lab = f"$n={n}$: {h} H, {t} T"
        ax.set_title(lab, loc="left", fontsize=7.6)
        prev = y
    axes[0, 0].text(TRUE + 0.03, 0.15, "true\n$\\theta$", color=lm.CORAL, fontsize=7)
    axes[0, 1].text(0.73, 1.1, "previous", color=lm.GRAY, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel(r"$\theta$", labelpad=1)
    fig.tight_layout(h_pad=0.9, w_pad=0.6)
    lm.save(fig, __file__, "ch05_strips")
    for n in ns:
        h = FLIPS[:n].sum()
        print(n, h, "mean", (1 + h) / (n + 2), "sd", stats.beta.std(1 + h, 1 + n - h))


def fig_priors():
    priors = [((1, 1), lm.GRAY, "flat  Beta(1, 1)"),
              ((50, 50), lm.BLUE, "fair-minded  Beta(50, 50)"),
              ((2, 8), lm.CORAL, "tails-leaning  Beta(2, 8)")]
    n = np.arange(0, 1001)
    h = np.concatenate([[0], np.cumsum(FLIPS)])
    fig, ax = lm.figure("text", aspect=0.6)
    x = n + 1
    for (a, b), c, lab in priors:
        aa = a + h; bb = b + n - h
        m = aa / (aa + bb)
        lo, hi = stats.beta.ppf([[0.025], [0.975]], aa, bb)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, lw=0)
        ax.plot(x, m, color=c, lw=1.6)
        print(lab, "n=0", m[0], "n=10", m[10], "n=100", m[100], "n=1000", m[1000], (lo[1000], hi[1000]))
    ax.axhline(TRUE, color=lm.INK, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1, 1001)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 2, 11, 101, 1001]); ax.set_xticklabels(["0", "1", "10", "100", "1000"])
    ax.set_xlabel("number of flips seen, $n$ (log scale)")
    ax.set_ylabel("posterior mean of $\\theta$\n(band: 95% credible interval)")
    ax.text(1.15, 0.53, "Beta(50, 50)", color=lm.BLUE, fontsize=7.8)
    ax.text(1.15, 0.66, "Beta(1, 1)", color=lm.GRAY, fontsize=7.8, va="center")
    ax.text(1.15, 0.12, "Beta(2, 8)", color=lm.CORAL, fontsize=7.8)
    ax.text(330, 0.74, "true $\\theta = 0.7$", fontsize=7.8, ha="center")
    fig.tight_layout()
    lm.save(fig, __file__, "ch05_priors")


def fig_gauss():
    mu0, tau0, s = 100.0, 20.0, 10.0
    xs = [118.0, 109.0, 115.0]
    mu = np.linspace(40, 160, 800)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.2), sharey=True)
    m, v = mu0, tau0 ** 2
    for i, (ax, x) in enumerate(zip(axes, xs)):
        prior = stats.norm.pdf(mu, m, np.sqrt(v))
        lik = stats.norm.pdf(mu, x, s)  # as a function of mu, this is already normalized
        prec = 1 / v + 1 / s ** 2
        m_new = (m / v + x / s ** 2) / prec
        v_new = 1 / prec
        post = stats.norm.pdf(mu, m_new, np.sqrt(v_new))
        ax.fill_between(mu, prior, color=lm.GRAY, alpha=0.15, lw=0)
        ax.plot(mu, prior, color=lm.GRAY, lw=1.4)
        ax.plot(mu, lik, "--", color=lm.BLUE, lw=1.2)
        ax.fill_between(mu, post, color=A, alpha=0.2, lw=0)
        ax.plot(mu, post, color=A, lw=1.9)
        ax.plot([x], [0], marker="^", color=lm.BLUE, ms=5, clip_on=False, zorder=5)
        ax.set_title(f"({'abc'[i]}) reading {i+1}: $x_{i+1}={x:.0f}$", loc="left", fontsize=8.2)
        ax.text(0.03, 0.93, f"before: sd {np.sqrt(v):.1f}\nafter: sd {np.sqrt(v_new):.1f}",
                transform=ax.transAxes, fontsize=7.2, va="top", color=lm.INK)
        ax.text(m_new, post.max() * 1.03, f"{m_new:.1f}", color=A, fontsize=7.4, ha="center", va="bottom")
        ax.set_xlabel("position $\\mu$ (metres)")
        ax.set_xticks([50, 100, 150])
        print("gauss", i + 1, m_new, v_new, np.sqrt(v_new))
        m, v = m_new, v_new
    axes[0].set_ylabel("density")
    axes[0].set_ylim(0, 0.085)
    axes[0].text(52, 0.024, "prior", color=lm.GRAY, fontsize=7.5)
    axes[0].text(128, 0.045, "likelihood", color=lm.BLUE, fontsize=7.5)
    axes[0].text(128, 0.055, "posterior", color=A, fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch05_gauss")


def fig_cromwell():
    """Margin figure: a prior that is zero above 0.5 versus one that is merely
    small there (2% of its mass), both updated on 70 heads in 100 flips."""
    t = np.linspace(0, 1, 2001); d = t[1] - t[0]
    lik = t ** 70 * (1 - t) ** 30
    lik = lik / lik.max()
    zero = np.where(t <= 0.5, 2.0, 0.0)
    small = np.where(t <= 0.5, 1.96, 0.04)
    fig, ax = lm.figure("margin", aspect=0.95)
    out = []
    for p, c, ls in [(zero, lm.CORAL, "-"), (small, A, "-")]:
        q = p * lik; q = q / (q.sum() * d)
        out.append((q[t > 0.5].sum() * d, (t * q).sum() * d))
        q = q / q.max()          # same height, for shape comparison
        ax.fill_between(t, q, color=c, alpha=0.15, lw=0)
        ax.plot(t, q, color=c, lw=1.3, ls=ls)
    ax.axvline(0.5, color=lm.GRAY, lw=0.7, ls=":")
    ax.text(0.03, 0.88, "prior zero\nabove 0.5", color=lm.CORAL, fontsize=7)
    ax.text(0.03, 0.50, "prior 2%\nabove 0.5", color=A, fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.3)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", ".5", "1"])
    ax.tick_params(labelsize=7)
    ax.set_xlabel(r"$\theta$", fontsize=7, labelpad=1)
    fig.tight_layout(pad=0.2)
    lm.save(fig, __file__, "ch05_cromwell")
    print("cromwell (mass above .5, mean):", out)


if __name__ == "__main__":
    fig_strips()
    fig_priors()
    fig_gauss()
    fig_cromwell()
