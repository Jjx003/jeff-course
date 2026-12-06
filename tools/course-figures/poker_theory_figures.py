#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the figures for the Poker Theory course.

Run with:

    uv run tools/course-figures/poker_theory_figures.py

Figures are written as SVG into `static/courses/poker-theory/`.

Poker math is a small set of closed forms — pot odds b/(1+2b), MDF 1/(1+b),
alpha b/(1+b), the Malmuth-Harville recursion — plus counting. Every number
plotted here is computed from those formulas or by exhaustive enumeration over
the deck, never typed in, so a figure cannot disagree with the module text that
states the same formula. The few hand-evaluation figures use the small 5-card
evaluator below, which is exhaustive (no sampling).

Diagrams are checked mechanically as they are written (overflow, overlap,
off-canvas, caption band). Set FIG_PREVIEW_DIR to also write PNGs.
"""

from __future__ import annotations

import itertools
import os
from collections import Counter
from functools import lru_cache
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "poker-theory"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFTGREY = "#94a3b8"
VIOLET = "#4a2b7a"
VIOLET_FILL = "#f2eff8"
TEAL = "#0f766e"
TEAL_FILL = "#ecf5f4"
AMBER = "#b45309"
AMBER_FILL = "#fdf4e7"
RED = "#dc2626"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
        # Dollar amounts are everywhere in this course; never parse them as math.
        "text.parse_math": False,
    }
)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom",
             linespacing=1.5)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


def _pct(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --------------------------------------------------------------------------
# A tiny exhaustive hand evaluator (used by the board-texture figure)
# --------------------------------------------------------------------------

RANKS = "23456789TJQKA"
DECK = [(r, s) for r in range(2, 15) for s in "shdc"]


def card(code: str):
    return (RANKS.index(code[0]) + 2, code[1])


def _straight_high(ranks) -> int | None:
    u = sorted(set(ranks), reverse=True)
    if 14 in u:
        u.append(1)  # the wheel
    run, best = 1, None
    for a, b in zip(u, u[1:]):
        run = run + 1 if a - b == 1 else 1
        if run >= 5:
            best = best or a + 4
    return best


def category(cards) -> int:
    """Hand category of the best 5 of up to 7 cards: 0 high card ... 8 straight flush."""
    ranks = [c[0] for c in cards]
    suits = Counter(c[1] for c in cards)
    flush_suit = next((s for s, n in suits.items() if n >= 5), None)
    if flush_suit and _straight_high([c[0] for c in cards if c[1] == flush_suit]):
        return 8
    counts = sorted(Counter(ranks).values(), reverse=True)
    if counts[0] == 4:
        return 7
    if counts[0] == 3 and len(counts) > 1 and counts[1] >= 2:
        return 6
    if flush_suit:
        return 5
    if _straight_high(ranks):
        return 4
    if counts[0] == 3:
        return 3
    if counts[0] == 2 and len(counts) > 1 and counts[1] == 2:
        return 2
    if counts[0] == 2:
        return 1
    return 0


# --------------------------------------------------------------------------
# 1. Rule of 2 and 4 against the exact count  (module 01)
# --------------------------------------------------------------------------


def exact_two(outs: int, unseen: int = 47) -> float:
    """P(at least one out in two cards) = 1 - C(unseen-outs, 2) / C(unseen, 2)."""
    return 1 - comb(unseen - outs, 2) / comb(unseen, 2)


def fig_equity_vs_outs() -> None:
    outs = np.arange(1, 21)
    two = np.array([100 * exact_two(int(o)) for o in outs])
    one = np.array([100 * o / 46 for o in outs])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True)
    panels = [
        (axes[0], two, 4 * outs, "Flop, two cards to come", "Rule of 4: outs × 4"),
        (axes[1], one, 2 * outs, "Turn, one card to come", "Rule of 2: outs × 2"),
    ]
    named = {4: "gutshot", 8: "open-ender", 9: "flush draw", 15: "combo draw"}
    for ax, exact, rule, title, rlabel in panels:
        ax.plot(outs, rule, color=AMBER, lw=1.8, ls=(0, (5, 3)), label=rlabel)
        ax.plot(outs, exact, color=VIOLET, lw=2.2, marker="o", ms=4,
                label="exact count")
        offsets = ({4: (-1.5, 13), 8: (-4.5, 11), 9: (3.5, -19), 15: (0.5, -21)}
                   if ax is axes[0] else
                   {4: (-1.0, 8), 8: (-4.5, 17), 9: (3.5, -19), 15: (0.5, -21)})
        for o, name in named.items():
            y = exact[o - 1]
            dx, dy = offsets[o]
            ax.annotate(f"{name}\n{o} outs: {y:.1f}%", xy=(o, y),
                        xytext=(o + dx, y + dy),
                        ha="center", fontsize=8.5, color=MUTED,
                        arrowprops=dict(arrowstyle="-", color=SOFTGREY, lw=0.8))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("outs")
        ax.set_xlim(0, 21)
        ax.set_ylim(0, 85)
        ax.set_xticks([1, 4, 8, 9, 12, 15, 20])
        _pct(ax)
        _clean(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].set_ylabel("chance to hit at least once")
    _finish(fig, "equity-vs-outs.svg",
            "Exact: 1 − C(47−n, 2)/C(47, 2) with two cards to come; n/46 with one card to come.\n"
            "The Rule of 4 runs ahead of the truth past about 9 outs (15 outs: 60% vs 54.1%); "
            "the Rule of 2 runs slightly behind (9 outs: 18% vs 19.6%).")


# --------------------------------------------------------------------------
# 2. Required equity against bet size  (module 03)
# --------------------------------------------------------------------------


def fig_required_equity() -> None:
    b = np.linspace(0, 2.6, 400)
    need = 100 * b / (1 + 2 * b)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(50, color=SOFTGREY, lw=1, ls=(0, (4, 3)))
    ax.text(258, 51.2, "limit: 50% as the bet grows without bound",
            ha="right", fontsize=8.5, color=MUTED)
    ax.plot(100 * b, need, color=VIOLET, lw=2.4)
    marks = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    for m in marks:
        y = 100 * m / (1 + 2 * m)
        n = next(o for o in range(1, 30) if 100 * exact_two(o) >= y)
        ax.plot(100 * m, y, "o", color=VIOLET, ms=6, zorder=5)
        ax.annotate(f"{y:.1f}%\n≥ {n} outs", xy=(100 * m, y),
                    xytext=(100 * m + 4, y - 10), fontsize=8.5, color=INK,
                    ha="left", va="top")
    ax.set_xlabel("villain's bet, as % of the pot before the bet")
    ax.set_ylabel("equity you need to call")
    ax.set_xlim(0, 260)
    ax.set_ylim(0, 56)
    ax.set_xticks([0, 25, 50, 75, 100, 150, 200, 250])
    _pct(ax)
    _pct(ax, "x")
    _clean(ax)
    _finish(fig, "required-equity-vs-bet.svg",
            "Needed equity = call / (pot + bet + call) = b / (1 + 2b) for a bet of b pots. "
            "Outs: the fewest whose exact\n"
            "two-card hit rate clears the price, if the call takes you to showdown. "
            "Doubling the bet never doubles the price.")


# --------------------------------------------------------------------------
# 3. EV of a pure bluff against fold frequency  (module 05)
# --------------------------------------------------------------------------


def fig_bluff_ev() -> None:
    P = 100
    f = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(0, color=MUTED, lw=1)
    for B, col, lab in [(50, TEAL, "bet $50 (half pot)"),
                        (100, VIOLET, "bet $100 (pot)"),
                        (200, AMBER, "bet $200 (2× pot)")]:
        ev = f * P - (1 - f) * B
        ax.plot(100 * f, ev, color=col, lw=2.2, label=lab)
        fstar = B / (P + B)
        ax.plot(100 * fstar, 0, "o", color=col, ms=7, zorder=5)
        ax.annotate(f"breaks even at\n{100 * fstar:.0f}% folds", xy=(100 * fstar, 0),
                    xytext=(100 * fstar + 2, -45 - B / 4), fontsize=8.5, color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax.set_xlabel("how often villain folds, f")
    ax.set_ylabel("EV of the bluff ($), pot = $100")
    ax.set_xlim(0, 100)
    ax.set_ylim(-210, 110)
    _pct(ax, "x")
    _clean(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _finish(fig, "bluff-ev-vs-fold.svg",
            "EV(bluff) = f·P − (1 − f)·B for a bluff with no showdown value. "
            "Each line crosses zero at f = B/(P + B),\n"
            "and its slope, P + B, is why a fold rate above break-even pays more "
            "the bigger the bet.")


# --------------------------------------------------------------------------
# 4. A 13x13 opening range  (module 07)
# --------------------------------------------------------------------------

UTG_RANGE = (
    {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66"}
    | {"AKs", "AQs", "AJs", "ATs", "A5s", "A4s", "A3s",
       "KQs", "KJs", "KTs", "QJs", "QTs", "JTs", "T9s"}
    | {"AKo", "AQo", "AJo", "KQo"}
)


def hand_label(i: int, j: int) -> str:
    order = RANKS[::-1]
    if i == j:
        return order[i] * 2
    hi, lo = order[min(i, j)], order[max(i, j)]
    return hi + lo + ("s" if i < j else "o")


def combos(label: str) -> int:
    return 6 if len(label) == 2 else (4 if label.endswith("s") else 12)


def fig_range_grid() -> None:
    total = sum(combos(h) for h in UTG_RANGE)
    assert sum(combos(hand_label(i, j)) for i in range(13) for j in range(13)) == 1326

    fig, ax = plt.subplots(figsize=(7.2, 6.75))
    ax.set_xlim(0, 13)
    ax.set_ylim(13, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax._diagram = False
    for i in range(13):
        for j in range(13):
            lab = hand_label(i, j)
            inn = lab in UTG_RANGE
            if inn:
                face = {6: VIOLET, 4: TEAL, 12: AMBER}[combos(lab)]
                ink = "white"
            else:
                face = "white"
                ink = SOFTGREY
            ax.add_patch(mpatches.Rectangle((j, i), 1, 1, facecolor=face,
                                            edgecolor=GRID, lw=1.0))
            ax.text(j + 0.5, i + 0.42, lab, ha="center", va="center",
                    fontsize=7.6, color=ink)
            if inn:
                ax.text(j + 0.5, i + 0.78, str(combos(lab)), ha="center",
                        va="center", fontsize=6.2, color=ink)
    handles = [mpatches.Patch(color=VIOLET, label="pair: 6 combos"),
               mpatches.Patch(color=TEAL, label="suited: 4 combos"),
               mpatches.Patch(color=AMBER, label="offsuit: 12 combos")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07),
              ncol=3, frameon=False, fontsize=9)
    n_pairs = sum(1 for h in UTG_RANGE if len(h) == 2)
    n_s = sum(1 for h in UTG_RANGE if h.endswith("s"))
    n_o = sum(1 for h in UTG_RANGE if h.endswith("o"))
    _finish(fig, "range-grid-utg.svg",
            f"A tight UTG opening range: {n_pairs} pairs × 6 + {n_s} suited × 4 + {n_o} offsuit × 12 "
            f"= {total} of 1,326 combos ({100 * total / 1326:.1f}%).\n"
            "Pairs on the diagonal, suited hands above it, offsuit below. "
            "Shaded cells are in the range;\n"
            "the small number is how many combos each cell contributes.")


# --------------------------------------------------------------------------
# 5. The bluff-catcher's EV against the bettor's bluff share  (module 09)
# --------------------------------------------------------------------------


def fig_bluffcatcher() -> None:
    P = 100
    x = np.linspace(0, 0.6, 241)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(0, color=MUTED, lw=1)
    for B, col, lab in [(50, TEAL, "facing $50 (half pot)"),
                        (100, VIOLET, "facing $100 (pot)"),
                        (200, AMBER, "facing $200 (2× pot)")]:
        ev = x * (P + B) - (1 - x) * B
        ax.plot(100 * x, ev, color=col, lw=2.2, label=lab)
        xs = B / (P + 2 * B)
        ax.plot(100 * xs, 0, "o", color=col, ms=7, zorder=5)
        ax.annotate(f"indifferent at\n{100 * xs:.0f}% bluffs", xy=(100 * xs, 0),
                    xytext=(100 * xs + 2.5, 40 + B / 3), fontsize=8.5, color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax.text(1, 10, "call loses", color=MUTED, fontsize=9, va="bottom")
    ax.text(59, -12, "call wins", color=MUTED, fontsize=9, ha="right", va="top")
    ax.set_xlabel("share of the bettor's betting range that is bluffs")
    ax.set_ylabel("EV of calling with a bluff-catcher ($)")
    ax.set_xlim(0, 60)
    ax.set_ylim(-210, 170)
    _pct(ax, "x")
    _clean(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _finish(fig, "bluffcatcher-ev.svg",
            "EV(call) = x·(P + B) − (1 − x)·B, pot P = $100. It is zero at "
            "x = B/(P + 2B): the bluff share that leaves the caller\n"
            "indifferent is exactly the pot odds the bet lays. Bluff more and every "
            "bluff-catcher calls; bluff less and they all fold.")


# --------------------------------------------------------------------------
# 6. MDF and alpha against bet size  (module 11)
# --------------------------------------------------------------------------


def fig_mdf_alpha() -> None:
    b = np.linspace(0, 3, 400)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(100 * b, 100 / (1 + b), color=VIOLET, lw=2.4,
            label="MDF = P/(P + B): continue at least this often")
    ax.plot(100 * b, 100 * b / (1 + b), color=AMBER, lw=2.4,
            label="α = B/(P + B): fold at most this often")
    for m in [0.25, 1 / 3, 0.5, 0.75, 1.0, 1.5, 2.0]:
        mdf = 100 / (1 + m)
        ax.plot(100 * m, mdf, "o", color=VIOLET, ms=5, zorder=5)
        ax.plot(100 * m, 100 - mdf, "o", color=AMBER, ms=5, zorder=5)
        ax.text(100 * m, mdf + 3.5, f"{mdf:.0f}%", ha="center", fontsize=8.2,
                color=VIOLET)
    ax.axvline(100, color=SOFTGREY, lw=1, ls=(0, (4, 3)))
    ax.text(102, 6, "pot-sized bet:\nboth 50%", fontsize=8.5, color=MUTED)
    ax.set_xlabel("bet, as % of the pot before the bet")
    ax.set_ylabel("share of the defending range")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 108)
    _pct(ax)
    _pct(ax, "x")
    _clean(ax)
    ax.legend(loc="center right", frameon=False, fontsize=9)
    _finish(fig, "mdf-alpha-vs-bet.svg",
            "The two curves always sum to 100%. Small bets demand very wide defence "
            "(a third-pot bet: 75%);\n"
            "MDF falls quickly up to pot size, then slowly: a 2× pot overbet still "
            "requires defending a third of the range.")


# --------------------------------------------------------------------------
# 7. Composition of a balanced betting range  (module 13)
# --------------------------------------------------------------------------


def fig_bet_composition() -> None:
    sizes = [(1 / 3, "33%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%"),
             (1.5, "150%"), (2.0, "200%")]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for k, (b, lab) in enumerate(sizes):
        bluff = 100 * b / (1 + 2 * b)
        ax.bar(k, 100 - bluff, color=VIOLET, width=0.62)
        ax.bar(k, bluff, bottom=100 - bluff, color=AMBER, width=0.62)
        ax.text(k, 100 - bluff / 2, f"{bluff:.0f}%", ha="center", va="center",
                color="white", fontsize=9.5)
        ax.text(k, (100 - bluff) / 2, f"{100 - bluff:.0f}%", ha="center",
                va="center", color="white", fontsize=9.5)
        ratio = (1 + b) / b
        ax.text(k, 103, f"{ratio:.2g} : 1", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.text(-0.55, 112, "value : bluff", fontsize=9, color=MUTED, ha="left")
    ax.set_xticks(range(len(sizes)), [s[1] for s in sizes])
    ax.set_xlabel("bet size, as % of the pot")
    ax.set_ylabel("share of the betting range")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    _pct(ax)
    _clean(ax)
    ax.grid(axis="x", visible=False)
    handles = [mpatches.Patch(color=VIOLET, label="value"),
               mpatches.Patch(color=AMBER, label="bluffs")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=False, fontsize=9, ncol=2)
    _finish(fig, "bet-composition-vs-size.svg",
            "Bluff share = B/(P + 2B), the pot odds the caller is laid; "
            "value : bluff = (P + B)/B = 1/α. Bigger bets carry more bluffs,\n"
            "but even a 2× pot overbet stays majority value: the bluff share "
            "never reaches 50%.")


# --------------------------------------------------------------------------
# 8. Geometric sizing: which constant fraction gets the stacks in  (module 13)
# --------------------------------------------------------------------------


def fig_geometric() -> None:
    P0, S = 100.0, 800.0
    spr = S / P0
    f_geo = ((1 + 2 * spr) ** (1 / 3) - 1) / 2
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    streets = ["start", "after flop", "after turn", "after river"]
    for f, col, lab in [(1 / 3, SOFTGREY, "33% pot"), (0.5, TEAL, "50% pot"),
                        (f_geo, VIOLET, f"{100 * f_geo:.1f}% pot (geometric)"),
                        (1.0, AMBER, "100% pot")]:
        pot, stack, path = P0, S, [S]
        for _ in range(3):
            bet = min(f * pot, stack)
            stack -= bet
            pot += 2 * bet
            path.append(stack)
        ax.plot(range(4), path, color=col, lw=2.4 if col == VIOLET else 1.8,
                marker="o", ms=5, label=f"{lab}: ${path[-1]:,.0f} left")
    ax.annotate("100% pot runs out early:\nthe river shove is only\n$400 into $900",
                xy=(3, 0), xytext=(1.25, 150), fontsize=8.5, color=AMBER,
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    ax.set_xticks(range(4), streets)
    ax.set_ylabel("chips behind ($)")
    ax.set_ylim(-30, 840)
    ax.set_xlim(-0.15, 3.25)
    _clean(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    _finish(fig, "geometric-sizing.svg",
            "Pot $100, stacks $800 (SPR 8), three streets, the same fraction of the "
            "pot bet and called each street.\n"
            "Only f = ((1 + 2·SPR)^(1/3) − 1)/2 ≈ 78.6% puts the last chip in "
            "exactly as a full-size river bet.")


# --------------------------------------------------------------------------
# 9. How much of the deck each flop connects with  (module 15)
# --------------------------------------------------------------------------

BOARDS = [
    ("A♥ 7♣ 2♦", "dry", ["Ah", "7c", "2d"]),
    ("A♠ A♣ 7♦", "paired, high", ["As", "Ac", "7d"]),
    ("7♠ 7♣ 2♦", "paired, low", ["7s", "7c", "2d"]),
    ("K♠ 9♠ 4♠", "monotone", ["Ks", "9s", "4s"]),
    ("T♥ 9♦ 8♣", "connected", ["Th", "9d", "8c"]),
    ("J♠ T♠ 9♥", "wet", ["Js", "Ts", "9h"]),
]


def classify(hole, board) -> str:
    cards = hole + board
    cat = category(cards)
    base = 1 if len({c[0] for c in board}) < 3 else 0  # a paired board already "is" a pair
    if cat >= 2 and cat > base:
        return "strong"
    suits = Counter(c[1] for c in cards)
    fd = any(n == 4 and any(h[1] == s for h in hole) for s, n in suits.items())
    ranks = [c[0] for c in cards]
    st_outs = sum(1 for r in range(2, 15)
                  if r not in ranks and _straight_high(ranks + [r]))
    if fd or st_outs >= 2:
        return "draw"
    if cat == 1 and cat > base:
        return "pair"
    return "nothing"


def fig_board_texture() -> None:
    cats = [("strong", "two pair or better", VIOLET),
            ("draw", "flush draw or open-ender", AMBER),
            ("pair", "one pair", TEAL),
            ("nothing", "nothing (incl. gutshots)", "#cbd5e1")]
    shares = []
    for _, _, codes in BOARDS:
        board = [card(c) for c in codes]
        rest = [c for c in DECK if c not in board]
        cnt = Counter(classify(list(h), board) for h in itertools.combinations(rest, 2))
        n = comb(len(rest), 2)
        shares.append({k: 100 * cnt[k] / n for k, _, _ in cats})

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y = np.arange(len(BOARDS))[::-1]
    left = np.zeros(len(BOARDS))
    for key, lab, col in cats:
        vals = np.array([s[key] for s in shares])
        ax.barh(y, vals, left=left, color=col, height=0.62, label=lab)
        for yi, l, v in zip(y, left, vals):
            if v >= 6:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8.5, color="white" if key != "nothing" else INK)
        left += vals
    ax.set_yticks(y, [f"{b}  ({t})" for b, t, _ in BOARDS])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of all 1,176 two-card hands")
    _pct(ax, "x")
    _clean(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=4,
              frameon=False, fontsize=8.5)
    _finish(fig, "board-texture-connectivity.svg",
            "Exhaustive count over every two-card hand left in the deck (not over a "
            "player's range). Made hands and pairs must use a\n"
            "hole card. On the dry A-7-2 most of the deck has nothing; on J♠T♠9♥ "
            "two hands in three have a pair, a draw or better.")


# --------------------------------------------------------------------------
# 10. Implied winnings a draw needs  (module 17)
# --------------------------------------------------------------------------


def fig_implied_odds() -> None:
    pot, bet = 100, 100
    final = pot + 2 * bet
    outs = np.arange(4, 17)
    need = np.array([max(0.0, bet * 46 / o - final) for o in outs])

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    cols = [VIOLET if v > 0 else TEAL for v in need]
    ax.bar(outs, need, color=cols, width=0.66)
    for o, v in zip(outs, need):
        ax.text(o, v + 12, f"${v:,.0f}" if v > 0 else "price\nalready\ngood",
                ha="center", va="bottom", fontsize=8.2,
                color=INK if v > 0 else TEAL)
    for o, name, y in [(4, "gutshot", -95), (8, "open-ender", -95),
                       (9, "flush draw", -150), (15, "flush +\nopen-ender", -95)]:
        ax.text(o, y, name, ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_xticks(outs)
    ax.set_xlabel("outs, one card to come", labelpad=34)
    ax.set_ylabel("extra $ you must win\nwhen you hit, to break even")
    ax.set_ylim(0, 1000)
    ax.set_xlim(3.3, 16.7)
    _clean(ax)
    ax.grid(axis="x", visible=False)
    _finish(fig, "implied-odds-needed.svg",
            "Turn: villain bets $100 into $100, so calling makes a $300 pot. Break-even "
            "needs (outs/46)·($300 + I) = $100,\n"
            "i.e. I = $100·46/outs − $300. A gutshot needs $850 more on the river — "
            "usually more than anyone has behind.")


# --------------------------------------------------------------------------
# 11. ICM: chips against prize equity  (module 18)
# --------------------------------------------------------------------------


def icm(stacks, prizes):
    """Malmuth-Harville: P(1st) = share of chips, then recurse on the rest."""
    n = len(stacks)
    prizes = list(prizes) + [0.0] * (n - len(prizes))

    @lru_cache(None)
    def ev(mask: int, place: int):
        res = [0.0] * n
        alive = [i for i in range(n) if mask >> i & 1]
        if not alive or place >= n:
            return tuple(res)
        tot = sum(stacks[i] for i in alive)
        for i in alive:
            p = stacks[i] / tot if tot > 0 else 1 / len(alive)
            res[i] += p * prizes[place]
            sub = ev(mask & ~(1 << i), place + 1)
            for j in alive:
                if j != i:
                    res[j] += p * sub[j]
        return tuple(res)

    return ev((1 << n) - 1, 0)


def fig_icm() -> None:
    T, prizes = 10_000, (500, 300, 200)
    cs = np.linspace(0, T, 201)
    vals = []
    for c in cs:
        if c <= 0:
            vals.append(prizes[-1])  # busted first: third place
            continue
        o = (T - c) / 2
        vals.append(icm((c, o, o), prizes)[0] if o > 0 else prizes[0])
    p3 = icm((2000, 4000, 4000), prizes)[0]
    p1 = icm((4000, 4000, 2000), prizes)[0]
    win = 0.8 * 500 + 0.2 * 300  # P2 busted: heads-up for 1st/2nd

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(cs, 1000 * cs / T, color=SOFTGREY, lw=1.6, ls=(0, (5, 3)),
            label="chip-proportional: chips × $0.10")
    ax.plot(cs, vals, color=VIOLET, lw=2.4, label="ICM prize equity")
    pts = [(2000, p3, "P3, 2,000 chips:\n$" + f"{p3:.0f}" + " (chips say $200)", (2300, 150)),
           (4000, p1, "P1, 4,000 chips:\n$" + f"{p1:.0f}" + " (chips say $400)", (4600, 245)),
           (8000, win, "P1 after winning the flip,\n8,000 chips: $" + f"{win:.0f}", (5600, 600))]
    for x, yv, text, xy in pts:
        ax.plot(x, yv, "o", color=VIOLET, ms=7, zorder=5)
        ax.annotate(text, xy=(x, yv), xytext=xy, fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=SOFTGREY, lw=0.8))
    ax.set_xlabel("your chips (of 10,000; the other two split the rest evenly)")
    ax.set_ylabel("your prize equity ($)")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1020)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _clean(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _finish(fig, "icm-chip-value.svg",
            "Three players, $1,000 pool paid $500/$300/$200, equity by the "
            "Malmuth-Harville recursion. The curve is concave: zero chips\n"
            "still guarantee $200, all 10,000 are worth only $500. Each chip you add "
            "is worth less than the one before it.")


# --------------------------------------------------------------------------
# Block diagrams
# --------------------------------------------------------------------------

import diagramkit  # noqa: E402
from diagramkit import Diagram  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


def fig_action_order() -> None:
    d = Diagram(52, caption_lines=2)
    w, gap = 13.0, 4.4
    pre = [("UTG", None, "op"), ("HJ", None, "op"), ("CO", None, "op"),
           ("BTN", None, "op"), ("SB", "posted ½", "inert"),
           ("BB", "acts last", "key")]
    post = [("SB", "acts first", "warn"), ("BB", None, "op"), ("UTG", None, "op"),
            ("HJ", None, "op"), ("CO", None, "op"), ("BTN", "acts last", "key")]
    d.note(0.5, 49, "Pre-flop: action starts left of the big blind", color=INK)
    d.row(38, 0.5, pre, w=w, h=11, gap=gap)
    d.note(0.5, 21, "Flop, turn and river: action starts left of the button",
           color=INK)
    d.row(10, 0.5, post, w=w, h=11, gap=gap)
    d.finish("action-order.svg",
             "Six-handed seats in the order they act. The blinds close the action "
             "pre-flop and then act first on every later street;\n"
             "the button acts last on the flop, turn and river in every hand it "
             "plays — position is fixed by the seat, not earned.")


def fig_decision_pipeline() -> None:
    d = Diagram(68, caption_lines=2)
    steps = [("1  Build both ranges", "modules 01, 07", "op"),
             ("2  Read the board", "modules 15, 16", "op"),
             ("3  Estimate the EV of each action", "modules 05, 17", "op"),
             ("4  Compare to the threshold", "modules 03, 11, 18", "op"),
             ("5  Choose the action", "modules 09, 13", "key")]
    d.column(50, 68, steps, w=62, h=10.4, gap=4)
    d.finish("decision-pipeline.svg",
             "The five-step decision loop from this module, with the modules that "
             "supply each step. Thresholds are pot odds\n"
             "for calls, MDF for defence, and ICM-adjusted break-even in "
             "tournaments.")


if __name__ == "__main__":
    fig_equity_vs_outs()
    fig_required_equity()
    fig_bluff_ev()
    fig_range_grid()
    fig_bluffcatcher()
    fig_mdf_alpha()
    fig_bet_composition()
    fig_geometric()
    fig_board_texture()
    fig_implied_odds()
    fig_icm()
    fig_action_order()
    fig_decision_pipeline()
