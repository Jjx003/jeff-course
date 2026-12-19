"""Chapter 7: cross-entropy.
Figures:
  ch07_ce_curve   - cross-entropy H(p, q) of a model q against a true
                    Bernoulli p = 0.7, as q varies: the floor is H(p) and
                    the gap above it is the KL divergence.
  ch07_ce_vs_mse  - for a sigmoid output q = sigma(z) and true label 1:
                    (a) cross-entropy -log q vs squared error (1-q)^2;
                    (b) the size of the gradient with respect to the logit z.
All curves are computed exactly from the formulas in the chapter."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_ce_curve():
    p = 0.7
    q = np.linspace(0.01, 0.99, 500)
    Hpq = -(p * np.log2(q) + (1 - p) * np.log2(1 - q))
    Hp = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    fig, ax = lm.figure("text", aspect=0.52)
    ax.fill_between(q, Hp, Hpq, color=lm.CORAL, alpha=0.12, lw=0)
    ax.plot(q, Hpq, color=lm.CORAL, lw=2)
    ax.axhline(Hp, color=A, lw=1.2)
    ax.fill_between(q, 0, Hp, color=A, alpha=0.07, lw=0)
    ax.axvline(p, color="#777777", lw=0.6, ls=(0, (3, 2)))
    ax.scatter([p], [Hp], color=A, s=26, zorder=5, edgecolor="white", lw=0.6)
    q0 = 0.25
    H0 = -(p * np.log2(q0) + (1 - p) * np.log2(1 - q0))
    ax.annotate("", xy=(q0, Hp), xytext=(q0, H0),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.8, shrinkA=0, shrinkB=0))
    lm.annotate(ax, r"gap $= D_{\mathrm{KL}}(p\,\|\,q) = %.2f$ bits" % (H0 - Hp) + "\n(wasted bits at $q=0.25$)",
                xy=(q0, (Hp + H0) / 2), xytext=(0.29, 2.35), color="#333333")
    ax.text(0.03, Hp / 2, r"$H(p) = %.2f$ bits: the unavoidable part" % Hp, fontsize=7.8, color=A, va="center")
    ax.text(0.86, 2.35, r"$H(p, q)$", fontsize=8.5, color=lm.CORAL)
    lm.annotate(ax, "minimum exactly\nat $q = p = 0.7$", xy=(p, Hp), xytext=(0.47, 1.35), color=A)
    ax.set_xlim(0, 1); ax.set_ylim(0, 3.0)
    ax.set_xlabel(r"model's probability of heads, $q$")
    ax.set_ylabel("bits per flip")
    lm.save(fig, __file__, "ch07_ce_curve")
    print("H(p)", Hp, "H(p,0.3)", H0, "KL", H0 - Hp)


def fig_ce_vs_mse():
    q = np.linspace(0.002, 0.998, 600)
    ce = -np.log(q)
    se = (1 - q) ** 2
    g_ce = 1 - q                    # |d(-log q)/dz| = 1 - q
    g_se = 2 * (1 - q) ** 2 * q     # |d(1-q)^2/dz| = 2(1-q) q(1-q)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.05),
                                 gridspec_kw=dict(wspace=0.38))
    a1.plot(q, ce, color=lm.CORAL)
    a1.plot(q, se, color=lm.BLUE)
    a1.set_ylim(0, 4.2); a1.set_xlim(0, 1)
    a1.text(0.10, 3.35, r"cross-entropy $-\log q$", color=lm.CORAL, fontsize=7.8)
    a1.text(0.42, 1.5, r"squared error $(1-q)^2$", color=lm.BLUE, fontsize=7.8)
    a1.set_xlabel(r"predicted $q$ for the true class", labelpad=1)
    a1.set_ylabel("loss", labelpad=1)
    a1.set_title("(a) the losses", fontsize=8.5, loc="left")
    a2.plot(q, g_ce, color=lm.CORAL)
    a2.plot(q, g_se, color=lm.BLUE)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1.08)
    a2.axvspan(0, 0.1, color=lm.GOLD, alpha=0.15, lw=0)
    a2.text(0.12, 0.93, r"$1-q$", color=lm.CORAL, fontsize=7.8)
    a2.text(0.22, 0.09, r"$2q(1-q)^2$", color=lm.BLUE, fontsize=7.8)
    lm.annotate(a2, "confidently\nwrong: squared\nerror barely\nlearns", xy=(0.03, 0.06), xytext=(0.6, 1.0),
                color="#555555", va="top")
    a2.set_xlabel(r"predicted $q$ for the true class", labelpad=1)
    a2.set_ylabel(r"gradient size $|\partial \mathcal{L}/\partial z|$", labelpad=1)
    a2.set_title("(b) the push on the logit", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch07_ce_vs_mse")
    for qq in [0.01, 0.5]:
        print(qq, "gce", 1 - qq, "gse", 2 * (1 - qq) ** 2 * qq)


if __name__ == "__main__":
    fig_ce_curve()
    fig_ce_vs_mse()
