"""Chapter 1: the base-rate trap.
 - ch01_base_rate_dots: 2,000 people (one dot each, 80 x 25 grid), prevalence 1%, sensitivity 95%, false-positive
   rate 5%  ->  20 ill (19 test positive), 1,980 well (99 test positive).
   Panel (b) keeps only the 118 positives: 19/118 = 16% are ill.
 - ch01_base_rate_curve: P(ill | positive) as a function of prevalence for tests
   whose sensitivity and specificity both equal 95%, 99% and 99.9%."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1E8449")

POP, PREV, SENS, FPR = 2000, 0.01, 0.95, 0.05


def posterior(prev, sens, fpr):
    return prev * sens / (prev * sens + (1 - prev) * fpr)


def fig_dots():
    ill = round(POP * PREV)                   # 20
    tp = round(ill * SENS)                    # 19
    fn = ill - tp                             # 1
    well = POP - ill                          # 1980
    fp = round(well * FPR)                    # 99
    tn = well - fp                            # 1881
    print(f"ill {ill} (TP {tp}, FN {fn}); well {well} (FP {fp}, TN {tn}); "
          f"P(ill|+) = {tp}/{tp+fp} = {tp/(tp+fp):.4f}; exact {posterior(PREV,SENS,FPR):.4f}")
    C_TP, C_FN, C_FP, C_TN = lm.ACCENT, "#A9D3B8", lm.CORAL, "#D3D7DD"
    # one dot per person, column-major in an 80 x 25 grid so the groups form tidy blocks
    cols, rows = 80, 25
    kinds = [C_TP] * tp + [C_FN] * fn + [C_FP] * fp + [C_TN] * tn
    assert len(kinds) == cols * rows
    xs, ys, cs = [], [], []
    for k, c in enumerate(kinds):
        col, row = divmod(k, rows)
        xs.append(col); ys.append(rows - 1 - row); cs.append(c)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                            gridspec_kw=dict(width_ratios=[80, 21], wspace=0.06))
    ax = axs[0]
    ax.scatter(xs, ys, s=6.5, c=cs, lw=0)
    ax.set_xlim(-0.8, cols - 0.2); ax.set_ylim(-12.5, rows - 0.3); ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) 2,000 people, 1% of them ill", fontsize=8.5, loc="left", pad=3)
    # direct labels in two rows under the grid
    items = [(C_TP, f"ill, test positive ({tp})"), (C_FP, f"well, test positive ({fp})"),
             (C_FN, f"ill, test negative ({fn})"), (C_TN, f"well, test negative ({tn:,})")]
    for i, (c, lab) in enumerate(items):
        x = 1 + 40 * (i % 2); y = -4.0 - 5.0 * (i // 2)
        ax.scatter([x], [y], s=22, color=c, lw=0)
        ax.text(x + 1.6, y, lab, va="center", fontsize=7.6, color=lm.INK)
    # (b) only the positives
    ax = axs[1]
    pos = [C_TP] * tp + [C_FP] * fp
    pc, pr = 11, 11
    px, py = [], []
    for k in range(len(pos)):
        row, col = divmod(k, pc)
        px.append(col); py.append(pr - 1 - row)
    ax.scatter(px, py, s=17, c=pos, lw=0)
    ax.set_xlim(-0.8, pc - 0.2); ax.set_ylim(-5.0, pr + 0.2); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"(b) the {tp + fp} who test positive", fontsize=8.5, loc="left", pad=3)
    ax.text((pc - 1) / 2, -2.0, rf"ill: ${tp}/{tp + fp} \approx {100*tp/(tp+fp):.0f}\%$",
            ha="center", va="center", fontsize=8.5, color=lm.ACCENT)
    lm.save(fig, __file__, "ch01_base_rate_dots")


def fig_curve():
    prev = np.logspace(-4, np.log10(0.5), 400)
    fig, ax = lm.figure("text", aspect=0.55)
    specs = [(0.95, lm.ACCENT, "95% test"), (0.99, lm.BLUE, "99% test"),
             (0.999, lm.PURPLE, "99.9% test")]
    for acc, col, lab in specs:
        post = posterior(prev, acc, 1 - acc)
        ax.plot(prev, post, color=col, lw=1.7)
        # direct label where the curve crosses 0.5 (prevalence = 1 - acc)
        xl = (1 - acc) * 0.62
        ax.text(xl, posterior(xl, acc, 1 - acc) + 0.04, lab, color=col, fontsize=8,
                ha="right", va="bottom")
        print(lab, "posterior at prev 1%:", round(posterior(0.01, acc, 1 - acc), 4),
              "at 0.1%:", round(posterior(0.001, acc, 1 - acc), 4))
    p0 = posterior(PREV, SENS, FPR)
    ax.plot([PREV], [p0], "o", color=lm.CORAL, ms=5, zorder=5)
    lm.annotate(ax, f"our example: 1% ill,\n95% test $\\Rightarrow$ {p0:.0%}",
                xy=(PREV, p0), xytext=(0.025, 0.08), color=lm.CORAL)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 0.5); ax.set_ylim(0, 1.02)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5])
    ax.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "50%"])
    ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("base rate: fraction of people who are ill (log scale)")
    ax.set_ylabel(r"$P(\mathrm{ill}\mid\mathrm{positive})$")
    lm.save(fig, __file__, "ch01_base_rate_curve")


if __name__ == "__main__":
    fig_dots()
    fig_curve()
