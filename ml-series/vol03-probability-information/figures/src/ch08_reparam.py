"""Chapter 8: gradients of expectations.
Figure ch08_reparam_var: estimating d/dmu E[x^2] for x ~ N(mu, sigma^2),
mu = 1, sigma = 0.5 (true value 2 mu = 2).
  (a) 200,000 single-sample estimates: score-function (log-derivative)
      f(x)(x - mu)/sigma^2 versus reparameterization 2(mu + sigma eps)
  (b) standard deviation of the N-sample average vs N (exact formulas,
      sqrt(21.75/N) and sqrt(1/N), with simulated checks)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
MU, SIG = 1.0, 0.5


def fig_reparam():
    rng = np.random.default_rng(21)
    eps = rng.standard_normal(200_000)
    x = MU + SIG * eps
    score = x ** 2 * (x - MU) / SIG ** 2
    rep = 2 * x
    v_score = MU ** 4 / SIG ** 2 + 14 * MU ** 2 + 15 * SIG ** 2
    v_rep = 4 * SIG ** 2
    print("means", score.mean(), rep.mean(), "vars", score.var(), v_score, rep.var(), v_rep)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.2),
                                   gridspec_kw=dict(width_ratios=[1.3, 1]))
    bins = np.linspace(-12, 16, 113)
    ax1.hist(score, bins=bins, density=True, color=lm.CORAL, alpha=0.45, lw=0)
    ax1.hist(rep, bins=bins, density=True, color=A, alpha=0.6, lw=0)
    ax1.axvline(2, color=lm.INK, lw=0.7, ls=":")
    ax1.set_xlim(-10, 14); ax1.set_yticks([])
    ax1.set_xlabel("one-sample gradient estimate")
    ax1.text(4.2, 0.40, f"reparameterization\nsd {np.sqrt(v_rep):.2f}", color=A, fontsize=7.4)
    ax1.text(5.0, 0.12, f"score function\nsd {np.sqrt(v_score):.2f}", color=lm.CORAL, fontsize=7.4)
    ax1.text(2.3, 0.78, "true value 2", fontsize=7.2)
    ax1.set_ylim(0, 0.85)
    ax1.text(-9.5, 0.55, f"{np.mean(score < 0):.0%} of score\nestimates\nhave the\nwrong sign", fontsize=7.0, color=lm.CORAL)
    ax1.set_title("(a) spread of the estimates", loc="left", fontsize=8.5)
    Ns = np.array([1, 3, 10, 30, 100, 300, 1000])
    ax2.plot(Ns, np.sqrt(v_score / Ns), color=lm.CORAL, lw=1.5)
    ax2.plot(Ns, np.sqrt(v_rep / Ns), color=A, lw=1.5)
    for N in Ns:
        R = 2000
        e = rng.standard_normal((R, N)); xx = MU + SIG * e
        ax2.plot(N, (xx ** 2 * (xx - MU) / SIG ** 2).mean(1).std(), "o", color=lm.CORAL, ms=2.8, mfc="white", mew=0.8)
        ax2.plot(N, (2 * xx).mean(1).std(), "o", color=A, ms=2.8, mfc="white", mew=0.8)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("samples averaged, $N$")
    ax2.set_ylabel("sd of estimate")
    ax2.set_title("(b) both shrink like $1/\\sqrt{N}$", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch08_reparam_var")


if __name__ == "__main__":
    fig_reparam()
