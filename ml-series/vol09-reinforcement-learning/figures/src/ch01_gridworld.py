"""Chapter 1: the 'bridge' gridworld used as a running example.

Produces three figures:
  ch01_gridworld  - the layout and the slippery-move rule
  ch01_policies   - two deterministic policies (arrows) and the state-visit
                    frequencies each one produces (simulated)
  ch01_returns    - distribution of returns under each policy, and a Monte
                    Carlo estimate of the expected return converging to the
                    exact value (computed by solving a linear system).

World: 7x5 grid, start S=(0,2), goal G=(6,2) (+10, ends episode), three
pits below the middle row (-10, ends episode), three wall cells above it.
Every other step costs -1. Moves succeed with prob 0.8 and slip to each
perpendicular direction with prob 0.1; bumping into a wall/edge = stay.
Undiscounted (gamma = 1): every episode ends with probability 1.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT

W, H = 7, 5
WALLS = {(2, 3), (3, 3), (4, 3)}
PITS = {(2, 1), (3, 1), (4, 1)}
GOAL, START = (6, 2), (0, 2)
MOVES = {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}
PERP = {"U": "LR", "D": "LR", "L": "UD", "R": "UD"}
CELLS = [(x, y) for x in range(W) for y in range(H) if (x, y) not in WALLS]
IDX = {c: i for i, c in enumerate(CELLS)}


def terminal(c):
    return c == GOAL or c in PITS


def step_dist(c, a):
    out = {}
    for b, p in [(a, 0.8), (PERP[a][0], 0.1), (PERP[a][1], 0.1)]:
        dx, dy = MOVES[b]
        n = (c[0] + dx, c[1] + dy)
        if not (0 <= n[0] < W and 0 <= n[1] < H) or n in WALLS:
            n = c
        out[n] = out.get(n, 0) + p
    return out


def reward(n):
    return 10 if n == GOAL else (-10 if n in PITS else -1)


def bridge(c):          # straight across the middle row
    x, y = c
    if y == 2:
        return "R"
    if y > 2:
        return "D" if x in (0, 1, 5, 6) else "R"
    return "U" if x in (0, 1, 5, 6) else "R"


def safe(c):            # up, across the top, and down
    x, y = c
    if y == 4:
        return "R" if x < 6 else "D"
    if x == 6:
        return "D" if y > 2 else "U"
    if x <= 1:
        return "U"
    if y == 3:
        return "D"                       # only (5,3) is open here
    if y == 2:
        return "L" if x <= 2 else "R"
    return "L" if x <= 2 else ("R" if x >= 5 else "L")


def exact_value(pi):
    """Expected return from every cell (solves a linear system; Chapter 3)."""
    n = len(CELLS)
    A, b = np.eye(n), np.zeros(n)
    for c in CELLS:
        if terminal(c):
            continue
        i = IDX[c]
        for nn, p in step_dist(c, pi(c)).items():
            b[i] += p * reward(nn)
            if not terminal(nn):
                A[i, IDX[nn]] -= p
    return np.linalg.solve(A, b)


def episode(pi, rng):
    c, G, visits = START, 0, [START]
    while not terminal(c):
        d = step_dist(c, pi(c))
        ns = list(d)
        c = ns[rng.choice(len(ns), p=list(d.values()))]
        G += reward(c)
        visits.append(c)
    return G, visits


# ---------------------------------------------------------------- drawing
def draw_grid(ax, shade=None, cmap=None, vmax=None, labels=True):
    for x in range(W):
        for y in range(H):
            c = (x, y)
            if c in WALLS:
                fc, ec = "#5B6168", "#5B6168"
            elif c in PITS:
                fc, ec = "#F6D5CC", lm.CORAL
            elif c == GOAL:
                fc, ec = "#D3EEDB", lm.GREEN
            elif shade is not None:
                fc, ec = cmap(min(shade[c] / vmax, 1.0)), "#C9CED4"
            else:
                fc, ec = "#F4F6F8", "#C9CED4"
            ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), 0.88, 0.88,
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=fc, ec=ec, lw=0.8))
    if labels:
        for p in PITS:
            ax.text(p[0] + 0.5, p[1] + 0.5, "pit\n$-10$", ha="center", va="center",
                    fontsize=7, color=lm.CORAL, linespacing=0.9)
        ax.text(GOAL[0] + 0.5, GOAL[1] + 0.5, "G\n$+10$", ha="center", va="center",
                fontsize=7.5, color="#24713C", linespacing=0.9, fontweight="bold")
        ax.text(START[0] + 0.5, START[1] + 0.5, "S", ha="center", va="center",
                fontsize=9, color=ACC, fontweight="bold")
    ax.set_xlim(-0.05, W + 0.05)
    ax.set_ylim(-0.05, H + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_arrows(ax, pi, color):
    for c in CELLS:
        if terminal(c):
            continue
        dx, dy = MOVES[pi(c)]
        x0, y0 = c[0] + 0.5 - 0.24 * dx, c[1] + 0.5 - 0.24 * dy
        ax.add_patch(FancyArrowPatch((x0, y0), (x0 + 0.48 * dx, y0 + 0.48 * dy),
                                     arrowstyle="-|>", mutation_scale=8,
                                     color=color, lw=1.2))


if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # ---------------- Figure 1: layout + slip rule
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.3))
    ax = fig.add_axes([0.0, 0.0, 0.70, 1.0])
    draw_grid(ax)
    # the two routes, faintly
    ax.annotate("", xy=(5.85, 2.5), xytext=(0.85, 2.5),
                arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.0, ls=(0, (3, 2))))
    ax.text(3.5, 2.5, "the bridge", ha="center", va="center", fontsize=7.5, color=ACC,
            bbox=dict(fc="#F4F6F8", ec="none", pad=0.6))
    ax.plot([0.5, 0.5, 6.5, 6.5], [2.85, 4.5, 4.5, 2.85], color=lm.PURPLE, lw=1.0,
            ls=(0, (3, 2)))
    ax.text(3.5, 4.5, "the long way round", ha="center", va="center", fontsize=7.5,
            color=lm.PURPLE, bbox=dict(fc="#F4F6F8", ec="none", pad=0.6))
    ax.text(3.5, 3.5, "wall", ha="center", va="center", fontsize=7.5, color="white")
    # slip rule panel
    bx = fig.add_axes([0.73, 0.12, 0.27, 0.76])
    bx.set_xlim(-1.6, 1.6); bx.set_ylim(-1.75, 1.75); bx.set_aspect("equal"); bx.axis("off")
    bx.add_patch(FancyBboxPatch((-0.42, -0.42), 0.84, 0.84,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#F4F6F8", ec="#C9CED4", lw=0.8))
    for (dx, dy, p, col) in [(1, 0, "0.8", ACC), (0, 1, "0.1", lm.GRAY), (0, -1, "0.1", lm.GRAY)]:
        bx.add_patch(FancyArrowPatch((0.45 * dx, 0.45 * dy), (1.2 * dx, 1.2 * dy),
                                     arrowstyle="-|>", mutation_scale=9, color=col,
                                     lw=1.6 if p == "0.8" else 1.0))
        bx.text(1.05 * dx + (0.0 if dx else 0.32), 1.05 * dy + (0.22 if dx else 0.0), p,
                fontsize=8, color=col, ha="center", va="center")
    bx.text(0, 0, "R", ha="center", va="center", fontsize=8.5, color=ACC, fontweight="bold")
    bx.text(0, -1.68, 'action "right"', ha="center", va="center", fontsize=7.5, color=lm.INK)
    lm.save(fig, __file__, "ch01_gridworld")

    # ---------------- Figure 2: policies + visit frequencies
    n_ep = 20000
    stats = {}
    for name, pi in [("bridge", bridge), ("safe", safe)]:
        counts = {c: 0 for c in CELLS}
        Gs = []
        for _ in range(n_ep):
            G, vis = episode(pi, rng)
            Gs.append(G)
            for c in set(vis):
                counts[c] += 1
        stats[name] = (counts, np.array(Gs))
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.75))
    fig.subplots_adjust(wspace=0.06, left=0.0, right=1.0, top=0.86, bottom=0.0)
    for ax, (name, pi, col, lab) in zip(axes, [("bridge", bridge, ACC, "(a) policy: take the bridge"),
                                               ("safe", safe, lm.PURPLE, "(b) policy: the long way round")]):
        counts = stats[name][0]
        frac = {c: counts[c] / n_ep for c in CELLS}
        draw_grid(ax, shade=frac, cmap=lm.cmap(), vmax=2.4, labels=False)
        ax.text(START[0] + 0.2, START[1] + 0.78, "S", fontsize=6.5, color=lm.INK, ha="center", va="center")
        draw_arrows(ax, pi, col)
        for p in PITS:
            ax.text(p[0] + 0.5, p[1] + 0.27, f"{frac[p]:.0%}", ha="center", va="center",
                    fontsize=6.5, color=lm.CORAL)
        ax.text(GOAL[0] + 0.5, GOAL[1] + 0.27, f"{frac[GOAL]:.0%}", ha="center", va="center",
                fontsize=6.5, color="#24713C")
        ax.set_title(lab, fontsize=8.5, color=col, pad=3)
    lm.save(fig, __file__, "ch01_policies")
    for name in stats:
        c = stats[name][0]
        print(name, "pit", sum(c[p] for p in PITS) / n_ep, "goal", c[GOAL] / n_ep)

    # ---------------- Figure 3: return histograms + Monte Carlo convergence
    vb, vs = exact_value(bridge)[IDX[START]], exact_value(safe)[IDX[START]]
    print("exact J: bridge %.3f safe %.3f" % (vb, vs))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                                 gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(wspace=0.28)
    Gb, Gsf = stats["bridge"][1], stats["safe"][1]
    bins = np.arange(-24.5, 6.5, 1)
    hb, _ = np.histogram(Gb, bins); hs, _ = np.histogram(Gsf, bins)
    ctr = bins[:-1] + 0.5
    a1.bar(ctr - 0.2, hb / n_ep, width=0.4, color=ACC, alpha=0.9, lw=0)
    a1.bar(ctr + 0.2, hs / n_ep, width=0.4, color=lm.PURPLE, alpha=0.85, lw=0)
    for v, col, ha, dx, txt in [(Gb.mean(), ACC, "right", -0.4, "bridge\nmean $%.2f$"), (Gsf.mean(), lm.PURPLE, "left", 0.4, "long way\nmean $%.2f$")]:
        a1.axvline(v, color=col, lw=1.0, ls="--", ymax=0.88)
        a1.text(v + dx, 0.43, txt % v, color=col, fontsize=7.5, ha=ha, va="center")
    lm.annotate(a1, "fell in a pit", xy=(-13, 0.05), xytext=(-21.5, 0.22), color=lm.CORAL)
    a1.text(4.9, 0.275, "clean\ncrossing", color=ACC, fontsize=7, ha="center", va="bottom")
    a1.set_xlim(-24.5, 6.5); a1.set_ylim(0, 0.52)
    a1.set_xlabel("return $G_0$ of one episode")
    a1.set_ylabel("fraction of episodes")
    a1.set_title("(a) returns over 20,000 episodes", fontsize=8.5)
    # MC convergence
    rng2 = np.random.default_rng(11)
    nmax = 2000
    for pi, col, v, lab, off in [(bridge, ACC, vb, "bridge", -0.8), (safe, lm.PURPLE, vs, "long way", 0.8)]:
        G = np.array([episode(pi, rng2)[0] for _ in range(nmax)])
        n = np.arange(1, nmax + 1)
        mean = np.cumsum(G) / n
        var = (np.cumsum(G ** 2) - n * mean ** 2) / np.maximum(n - 1, 1)
        se = np.sqrt(var / n)
        a2.fill_between(n[9:], (mean - 2 * se)[9:], (mean + 2 * se)[9:], color=col, alpha=0.15, lw=0)
        a2.plot(n, mean, color=col, lw=1.2)
        a2.axhline(v, color=col, lw=0.8, ls=":")
        a2.text(nmax * 1.04, v + off, f"{lab}\n$J={v:.2f}$", color=col, fontsize=7.5, va="center")
    a2.set_xscale("log"); a2.set_xlim(10, nmax); a2.set_ylim(-8, 3)
    a2.set_xlabel("number of episodes averaged, $n$")
    a2.set_ylabel("running average of $G_0$")
    a2.set_title(r"(b) Monte Carlo estimate $\pm 2$ s.e.", fontsize=8.5)
    lm.save(fig, __file__, "ch01_returns")
    print("bridge median", np.median(Gb), "safe median", np.median(Gsf))
    print("P(bridge beats safe-median)", (Gb > np.median(Gsf)).mean())
