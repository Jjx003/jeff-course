"""Chapter 1: the 36-outcome sample space of two dice.
 - ch01_dice_events: events are subsets (sum is 7; at least one six; both)
 - ch01_dice_conditional: conditioning = zooming in on the outcomes in B
 - ch01_independence: independence as "the same share inside B as overall"
All counts are computed here by enumerating the 36 outcomes."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from fractions import Fraction
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

lm.setup(accent="1E8449")
OUT = [(i, j) for i in range(1, 7) for j in range(1, 7)]   # (first die, second die)
PALE = "#F1F3F5"


def prob(ev, given=None):
    pool = [o for o in OUT if given is None or given(o)]
    return Fraction(sum(1 for o in pool if ev(o)), len(pool))


def grid(ax, colour_of, label_of=None, dim=None, frame=None):
    """Draw the 6x6 grid. colour_of(o) -> face colour; dim(o) -> True to grey out."""
    for (i, j) in OUT:
        fc = colour_of((i, j))
        alpha = 1.0
        if dim is not None and dim((i, j)):
            fc, alpha = "#FFFFFF", 1.0
        ax.add_patch(FancyBboxPatch((i - 0.42, j - 0.42), 0.84, 0.84,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec="#D5D8DC" if fc in (PALE, "#FFFFFF") else "none",
                                    lw=0.6, alpha=alpha))
        if label_of is not None:
            t = label_of((i, j))
            if t:
                ax.text(i, j, t, ha="center", va="center", fontsize=6.5, color="#FFFFFF")
    if frame is not None:
        (x0, y0, x1, y1) = frame
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=lm.INK,
                               lw=1.1, ls=(0, (3, 2)), zorder=5))
    ax.set_xlim(0.4, 6.6); ax.set_ylim(0.4, 6.6); ax.set_aspect("equal")
    ax.set_xticks(range(1, 7)); ax.set_yticks(range(1, 7))
    ax.tick_params(length=0, labelsize=7, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)


def below(ax, text, line=0, color=lm.INK, size=8):
    ax.text(0.5, -0.235 - 0.13 * line, text, transform=ax.transAxes, ha="center", va="top",
            fontsize=size, color=color)


def fig_events():
    A = lambda o: o[0] + o[1] == 7
    B = lambda o: 6 in o
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.55),
                            gridspec_kw=dict(wspace=0.28))
    specs = [
        ("(a) $A$: the sum is 7", A, lm.ACCENT, prob(A)),
        ("(b) $B$: at least one six", B, lm.CORAL, prob(B)),
        (r"(c) $A\cap B$: both at once", lambda o: A(o) and B(o), lm.PURPLE,
         prob(lambda o: A(o) and B(o))),
    ]
    for ax, (title, ev, col, p) in zip(axs, specs):
        grid(ax, lambda o, ev=ev, col=col: col if ev(o) else PALE)
        ax.set_title(title, fontsize=8.5, loc="left", pad=4)
        n = int(p * 36)
        below(ax, f"{n} of 36 outcomes, so $P = {n}/36$", color=col)
        ax.set_xlabel("first die", fontsize=7.5, labelpad=1)
        ax.set_ylabel("second die", fontsize=7.5, labelpad=1)
    print("P(A)", prob(A), "P(B)", prob(B), "P(A and B)", prob(lambda o: A(o) and B(o)))
    lm.save(fig, __file__, "ch01_dice_events")


def fig_conditional():
    A = lambda o: o[0] + o[1] >= 10
    B = lambda o: o[0] >= 4
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.55),
                            gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    grid(ax, lambda o: lm.ACCENT if A(o) else PALE)
    ax.set_title("(a) before: the whole world", fontsize=8.5, loc="left", pad=4)
    below(ax, r"$A$: sum $\geq 10$", 0, lm.ACCENT)
    below(ax, r"$P(A) = 6/36 = 1/6$", 1, lm.ACCENT)
    ax = axs[1]
    grid(ax, lambda o: lm.ACCENT if (A(o) and B(o)) else "#D6EADF",
         dim=lambda o: not B(o), frame=(3.5, 0.5, 6.5, 6.5))
    ax.set_title("(b) after learning $B$", fontsize=8.5, loc="left", pad=4)
    below(ax, r"$B$ (dashed): first die $\geq 4$", 0, lm.INK)
    below(ax, r"$P(A \mid B) = 6/18 = 1/3$", 1, lm.ACCENT)
    for a in axs:
        a.set_xlabel("first die", fontsize=7.5, labelpad=1)
        a.set_ylabel("second die", fontsize=7.5, labelpad=1)
    print("P(A)", prob(A), "P(A|B)", prob(A, B))
    lm.save(fig, __file__, "ch01_dice_conditional")


def fig_independence():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.6),
                            gridspec_kw=dict(wspace=0.22, width_ratios=[1.3, 1, 1]))
    # (a) the area picture
    ax = axs[0]
    pa, pb = 0.4, 0.55
    ax.add_patch(Rectangle((0, 0), 1, 1, fc=PALE, ec="#BBBBBB", lw=0.6))
    ax.add_patch(Rectangle((0, 0), pa, 1, fc=lm.ACCENT, alpha=0.30, lw=0))
    ax.add_patch(Rectangle((0, 1 - pb), 1, pb, fc=lm.CORAL, alpha=0.30, lw=0))
    ax.add_patch(Rectangle((0, 1 - pb), pa, pb, fc="none", ec=lm.PURPLE, lw=1.3))
    ax.text(pa / 2, 1 - pb / 2, r"$A\cap B$" "\n" r"$0.4\times0.55$",
            ha="center", va="center", fontsize=7.2, color=lm.INK)
    ax.text(pa / 2, (1 - pb) / 2, "$A$", ha="center", va="center", fontsize=9, color=lm.ACCENT)
    ax.text(pa + (1 - pa) / 2, 1 - pb / 2, "$B$", ha="center", va="center", fontsize=9,
            color=lm.CORAL)
    ax.annotate("", xy=(0, -0.07), xytext=(pa, -0.07),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=lm.ACCENT))
    ax.text(pa / 2, -0.15, "$P(A)=0.4$", ha="center", va="top", fontsize=7.2, color=lm.ACCENT)
    ax.annotate("", xy=(1.06, 1 - pb), xytext=(1.06, 1),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=lm.CORAL))
    ax.text(1.10, 1 - pb / 2, "$P(B)$\n$=0.55$", ha="left", va="center", fontsize=7.2,
            color=lm.CORAL)
    ax.set_xlim(-0.03, 1.38); ax.set_ylim(-0.30, 1.04); ax.axis("off")
    ax.set_title("(a) independent strips", fontsize=8.5, loc="left", pad=4)

    # (b) and (c) dice
    B = lambda o: o[0] % 2 == 0
    for ax, target, title in [(axs[1], 7, "(b) $B$ = first even, $A$ = sum 7"),
                              (axs[2], 8, "(c) $B$ = first even, $A$ = sum 8")]:
        A = lambda o, t=target: o[0] + o[1] == t
        colour = lambda o, A=A: (lm.PURPLE if (A(o) and B(o)) else
                                 lm.ACCENT if A(o) else
                                 "#F7DDD5" if B(o) else PALE)
        grid(ax, colour)
        pA, pAB = prob(A), prob(A, B)
        same = pA == pAB
        ax.set_title(title, fontsize=8.5, loc="left", pad=4)
        below(ax, f"overall: $P(A)={pA.numerator}/{pA.denominator}$", 0, lm.ACCENT, 7.6)
        below(ax, f"inside $B$: $P(A\\mid B)={pAB.numerator}/{pAB.denominator}$"
              + ("  (same)" if same else "  (different)"), 1, lm.PURPLE, 7.6)
        ax.set_xlabel("first die", fontsize=7.5, labelpad=1)
        ax.set_ylabel("second die", fontsize=7.5, labelpad=1)
        print(title, "P(A)", pA, "P(A|B)", pAB, "P(A)P(B)", pA * prob(B),
              "P(AB)", prob(lambda o: A(o) and B(o)))
    # give panel (a) the same vertical extent as the square dice panels
    fig.canvas.draw()
    pb_ = axs[1].get_position(); pa_ = axs[0].get_position()
    axs[0].set_position([pa_.x0, pb_.y0 - 0.02, pa_.width, pb_.height + 0.02])
    lm.save(fig, __file__, "ch01_independence")


if __name__ == "__main__":
    fig_events()
    fig_conditional()
    fig_independence()
