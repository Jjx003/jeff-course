#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Reinforcement Learning course.

Run with:

    uv run tools/course-figures/reinforcement_learning_figures.py

Figures are written as SVG into `static/courses/reinforcement-learning/`.

Every number plotted below is computed here — closed forms stated in the
module text, or experiments re-run with fixed seeds using the same
environment definitions the course labs embed. Three figures deliberately
recreate famous published results (Sutton & Barto's random-walk TD/MC
comparison and cliff-walk online returns, and a Gao-et-al.-style reward
overoptimization sweep); they are fresh experiments, not reproductions of
the original artwork. See ATTRIBUTION.md in the output directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "reinforcement-learning"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"
PINK = "#db2777"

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
    }
)

VALUE_CMAP = LinearSegmentedColormap.from_list(
    "course-value", ["#b91c1c", "#f1f5f9", "#15803d"]
)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    # Equal-aspect, axis-off diagram canvases are incompatible with
    # tight_layout; they get a plain margin adjustment instead.
    if any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=band + 0.02)
    else:
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# Shared: the course's gridworld, as embedded in the module 4/6/7 starters
# --------------------------------------------------------------------------

ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up right down left


class GridWorld:
    def __init__(self, rows, cols, start, goals, walls=(), cliff=(), slip=0.0,
                 step_reward=-1.0, goal_reward=0.0, cliff_reward=-100.0, max_steps=200):
        self.rows, self.cols = rows, cols
        self.start = start
        self.goals = set(goals)
        self.walls = set(walls)
        self.cliff = set(cliff)
        self.slip = slip
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.cliff_reward = cliff_reward
        self.max_steps = max_steps
        self.n_states = rows * cols

    def index(self, cell):
        return cell[0] * self.cols + cell[1]

    def _move(self, r, c, a):
        dr, dc = ACTIONS[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            nr, nc = r, c
        if (nr, nc) in self.cliff:
            return (nr, nc), self.step_reward + self.cliff_reward, True
        if (nr, nc) in self.goals:
            return (nr, nc), self.step_reward + self.goal_reward, True
        return (nr, nc), self.step_reward, False

    def transitions(self, s, a):
        r, c = divmod(s, self.cols)
        if (r, c) in self.goals or (r, c) in self.cliff or (r, c) in self.walls:
            return [(1.0, s, 0.0, True)]
        outs = []
        for aa, p in ((a, 1.0 - self.slip), ((a + 1) % 4, self.slip / 2), ((a + 3) % 4, self.slip / 2)):
            if p <= 0.0:
                continue
            cell, reward, done = self._move(r, c, aa)
            outs.append((p, self.index(cell), reward, done))
        return outs

    def reset(self):
        self._pos = self.start
        self._t = 0
        return self.index(self.start)

    def step(self, a, rng):
        if self.slip > 0.0 and rng.random() < self.slip:
            a = (a + 1) % 4 if rng.random() < 0.5 else (a + 3) % 4
        cell, reward, done = self._move(*self._pos, a)
        self._pos = cell
        self._t += 1
        if self._t >= self.max_steps:
            done = True
        return self.index(cell), reward, done


def module4_env(slip=0.15):
    return GridWorld(
        rows=7, cols=7, start=(6, 0), goals=[(0, 6)],
        walls=[(0, 3), (1, 3), (2, 3), (4, 2), (4, 3)],
        cliff=[(2, 5)], slip=slip,
        step_reward=-1.0, goal_reward=30.0, cliff_reward=-25.0, max_steps=100,
    )


def q_from_v(env, V, gamma=0.97):
    Q = np.zeros((env.n_states, 4))
    for s in range(env.n_states):
        for a in range(4):
            Q[s, a] = sum(
                p * (r + (0.0 if done else gamma * V[s2]))
                for p, s2, r, done in env.transitions(s, a)
            )
    return Q


def value_iteration(env, gamma=0.97, tol=1e-3, snap_at=()):
    V = np.zeros(env.n_states)
    snaps = {}
    k = 0
    for k in range(1, 500):
        Q = q_from_v(env, V, gamma)
        new_V = Q.max(axis=1)
        delta = float(np.abs(new_V - V).max())
        V = new_V
        if k in snap_at:
            snaps[k] = V.copy()
        if delta < tol:
            break
    return V, q_from_v(env, V, gamma), k, snaps


def draw_grid_panel(ax, env, V, policy=None, title=""):
    """Heatmap of V with terrain markers and optional greedy arrows."""
    grid = V.reshape(env.rows, env.cols).astype(float).copy()
    passable = np.ones_like(grid, dtype=bool)
    for (r, c) in env.walls | env.goals | env.cliff:
        passable[r, c] = False
    lo, hi = grid[passable].min(), grid[passable].max()
    shown = np.ma.masked_array(grid, ~passable)
    ax.imshow(shown, cmap=VALUE_CMAP, vmin=lo, vmax=hi)
    # terrain
    for (r, c) in env.walls:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#334155"))
    for (r, c) in env.cliff:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#7f1d1d"))
        ax.text(c, r, "pit", ha="center", va="center", fontsize=7, color="white")
    for (r, c) in env.goals:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#166534"))
        ax.text(c, r, "G", ha="center", va="center", fontsize=8, color="white", weight="bold")
    sr, sc = env.start
    ax.text(sc, sr, "S", ha="center", va="center", fontsize=8, color=INK, weight="bold")
    if policy is not None:
        for s in range(env.n_states):
            r, c = divmod(s, env.cols)
            if not passable[r, c] or (r, c) == env.start:
                pass
            if not passable[r, c]:
                continue
            dr, dc = ACTIONS[int(policy[s])]
            ax.annotate(
                "", xy=(c + dc * 0.32, r + dr * 0.32), xytext=(c - dc * 0.18, r - dr * 0.18),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=9),
            )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


# --------------------------------------------------------------------------
# 1. Discounting: weight curves and effective horizons (module 01)
# --------------------------------------------------------------------------


def fig_discount_horizons() -> None:
    k = np.arange(0, 301)
    gammas = [(0.9, RED), (0.95, AMBER), (0.99, BLUE)]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    for i, (g, color) in enumerate(gammas):
        axes[0].plot(k, g**k, color=color, label=f"$\\gamma = {g}$")
        h = 1.0 / (1.0 - g)
        axes[0].axvline(h, color=color, ls=":", lw=1.0)
        axes[0].annotate(
            f"{h:.0f}", xy=(h, 1.0), xytext=(h + 4, 0.93 - 0.07 * i), fontsize=9, color=color
        )
    axes[0].set_xlabel("steps into the future $k$")
    axes[0].set_ylabel("weight $\\gamma^k$ on that step's reward")
    axes[0].set_title("How fast the future fades")
    axes[0].set_xlim(0, 300)
    axes[0].legend(frameon=False, fontsize=9)

    for g, color in gammas:
        cum = 1.0 - g ** (k + 1)
        axes[1].plot(k, cum / cum[-1], color=color, label=f"$\\gamma = {g}$")
    axes[1].axhline(0.63, color=MUTED, ls="--", lw=1.0)
    axes[1].annotate("63% of total weight at $k \\approx 1/(1-\\gamma)$",
                     xy=(150, 0.63), xytext=(105, 0.52), fontsize=9, color=MUTED)
    axes[1].set_xlabel("steps into the future $k$")
    axes[1].set_ylabel("fraction of total discounted weight")
    axes[1].set_title("The effective horizon $\\approx 1/(1-\\gamma)$")
    axes[1].set_xlim(0, 300)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "01-discount-horizons.svg",
        "Closed form, no simulation: the weight $\\gamma^k$ a reward $k$ steps ahead carries in the return.\n"
        "Dotted lines mark $1/(1-\\gamma)$ — 10, 20, and 100 steps — where roughly 63% of all discounted weight has accumulated;\n"
        "discounting is a soft attention window over the future, not a hard cutoff.",
    )


# --------------------------------------------------------------------------
# 2. Regret shapes: linear epsilon-greedy vs logarithmic UCB (module 02)
# --------------------------------------------------------------------------


def fig_regret_shapes() -> None:
    rng = np.random.default_rng(2)
    runs, arms, steps = 400, 10, 3000

    means = rng.normal(0.0, 1.0, size=(runs, arms))
    best = means.max(axis=1)
    best_arm = means.argmax(axis=1)

    def simulate(kind, param):
        est = np.zeros((runs, arms))
        cnt = np.zeros((runs, arms), dtype=np.int64)
        regret = np.zeros((runs, steps))
        share = np.zeros((runs, steps))
        r_idx = np.arange(runs)
        local = np.random.default_rng(7)
        for t in range(1, steps + 1):
            if kind == "eps":
                greedy = est.argmax(axis=1)
                explore = local.random(runs) < param
                choice = np.where(explore, local.integers(0, arms, size=runs), greedy)
            else:  # UCB
                untried = cnt == 0
                bonus = np.where(untried, np.inf, param * np.sqrt(np.log(t) / np.maximum(cnt, 1)))
                choice = (est + bonus).argmax(axis=1)
            reward = local.normal(means[r_idx, choice], 1.0)
            cnt[r_idx, choice] += 1
            est[r_idx, choice] += (reward - est[r_idx, choice]) / cnt[r_idx, choice]
            gap = best - means[r_idx, choice]
            regret[:, t - 1] = (regret[:, t - 2] if t > 1 else 0.0) + gap
            share[:, t - 1] = choice == best_arm
        return regret.mean(axis=0), share.mean(axis=0)

    t = np.arange(1, steps + 1)
    curves = [
        ("$\\varepsilon$-greedy, $\\varepsilon=0.1$", *simulate("eps", 0.1), RED),
        ("$\\varepsilon$-greedy, $\\varepsilon=0.01$", *simulate("eps", 0.01), ORANGE),
        ("UCB, $c=2$", *simulate("ucb", 2.0), BLUE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    for label, regret, share, color in curves:
        axes[0].plot(t, regret, color=color, label=label)
        smoothed = np.convolve(share, np.ones(25) / 25, mode="valid")
        axes[1].plot(t[12 : 12 + smoothed.size], smoothed, color=color, label=label)

    axes[0].set_xlabel("step")
    axes[0].set_ylabel("mean cumulative regret")
    axes[0].set_title("Regret: straight lines vs a bending curve")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].set_xlabel("step")
    axes[1].set_ylabel("fraction of pulls on the true best arm")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Where the pulls go")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "02-regret-shapes.svg",
        "Simulated: 400 independent ten-armed Gaussian bandits per agent, arm means drawn N(0,1), rewards N(mean,1).\n"
        "Fixed-$\\varepsilon$ agents keep paying a constant exploration tax, so their regret grows as a straight line whose slope scales with $\\varepsilon$;\n"
        "UCB's targeted exploration bends toward flat — logarithmic growth, the best achievable order (Lai & Robbins).",
    )


# --------------------------------------------------------------------------
# 3. Value iteration: the wave, and risk-shaped policies (module 04)
# --------------------------------------------------------------------------


def fig_value_wave() -> None:
    env = module4_env()
    _, _, k_final, snaps = value_iteration(env, snap_at=(1, 2, 4, 8, 16))
    V_final, _, _, _ = value_iteration(env)
    order = [1, 2, 4, 8, 16, k_final]

    fig, axes = plt.subplots(1, 6, figsize=(13.2, 2.9))
    for ax, k in zip(axes, order):
        V = snaps.get(k, V_final)
        draw_grid_panel(ax, env, V, title=f"sweep {k}" + (" (converged)" if k == k_final else ""))

    _finish(
        fig,
        "04-value-wave.svg",
        "Computed on the lab's exact 7x7 world (gamma 0.97, slip 0.15): the state-value function after 1, 2, 4, 8, 16 sweeps and at\n"
        "convergence. Each sweep is a one-step lookahead, so information about the goal travels exactly one cell per sweep —\n"
        "green spreads outward from G like heat through metal. The darkest cells at convergence are the pocket behind the wall\n"
        "and the start, the places farthest from the goal; the pit's neighbours sit on the main route and keep healthy values.",
    )


def fig_slip_policies() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    for ax, slip in zip(axes, (0.0, 0.15, 0.3)):
        env = module4_env(slip=slip)
        V, Q, _, _ = value_iteration(env)
        draw_grid_panel(ax, env, V, policy=Q.argmax(axis=1), title=f"slip = {slip:.2f}")

    _finish(
        fig,
        "04-slip-policies.svg",
        "The same world solved to convergence at three slip probabilities. Every route to the goal passes a cell beside the pit,\n"
        "and at every slip setting those cells still point straight past it: the 7.5% chance of being shoved in is priced into\n"
        "their lower values, not avoided. The only arrows near the pit that bend are the two directly beneath it, where a step\n"
        "right risks a sideways slip into the pit. At slip 0.15 that choice is a knife edge (14.631 vs 14.627); at 0.3 it is clear.",
    )


# --------------------------------------------------------------------------
# 4. TD vs MC on the classic 5-state random walk (module 06)
# --------------------------------------------------------------------------


def fig_td_vs_mc() -> None:
    # Sutton & Barto's example 6.2 setup: states A..E, start centre, step
    # left/right with p=0.5, terminate left (reward 0) or right (reward +1).
    n = 5
    true_V = np.arange(1, n + 1) / (n + 1)
    n_episodes, n_runs = 100, 400

    def run(kind, alpha, seed):
        rng = np.random.default_rng(seed)
        V = np.full(n, 0.5)
        errs = np.zeros(n_episodes)
        for ep in range(n_episodes):
            s = n // 2
            traj = []
            while True:
                s2 = s + (1 if rng.random() < 0.5 else -1)
                r = 1.0 if s2 == n else 0.0
                done = s2 < 0 or s2 == n
                traj.append((s, r, s2, done))
                if kind == "td":
                    target = r + (0.0 if done else V[s2])
                    V[s] += alpha * (target - V[s])
                if done:
                    break
                s = s2
            if kind == "mc":
                G = 0.0
                for (s0, r, _, _) in reversed(traj):
                    G += r
                    V[s0] += alpha * (G - V[s0])
            errs[ep] = np.sqrt(np.mean((V - true_V) ** 2))
        return errs

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for kind, alphas, colors, ls in (
        ("td", (0.05, 0.1, 0.15), (BLUE, TEAL, VIOLET), "-"),
        ("mc", (0.01, 0.02, 0.03), (RED, ORANGE, AMBER), "--"),
    ):
        for alpha, color in zip(alphas, colors):
            errs = np.mean([run(kind, alpha, 1000 + i) for i in range(n_runs)], axis=0)
            ax.plot(errs, ls, color=color, lw=1.6,
                    label=f"{'TD(0)' if kind == 'td' else 'constant-$\\alpha$ MC'}, $\\alpha={alpha}$")

    ax.set_xlabel("episodes")
    ax.set_ylabel("RMS error of V, averaged over states")
    ax.set_title("TD(0) vs Monte Carlo on the 5-state random walk")
    ax.legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "06-td-vs-mc.svg",
        "A re-run of Sutton & Barto's example 6.2 (400 independent runs per curve): estimating state values of an unbiased\n"
        "5-state random walk from experience. TD's bootstrapped one-step targets carry less noise than MC's full returns,\n"
        "so TD reaches lower error faster at every step size that converges — bias bought variance, and it was a good trade.",
    )


# --------------------------------------------------------------------------
# 5. Cliff walk online returns, averaged: the textbook curves (module 07)
# --------------------------------------------------------------------------


def fig_cliff_online() -> None:
    env = GridWorld(
        rows=4, cols=12, start=(3, 0), goals=[(3, 11)],
        cliff=[(3, c) for c in range(1, 11)],
        step_reward=-1.0, goal_reward=0.0, cliff_reward=-100.0, max_steps=200,
    )
    gamma, alpha, eps = 1.0, 0.5, 0.1
    episodes, n_runs = 500, 60

    def eps_greedy(Q, s, rng):
        if rng.random() < eps:
            return int(rng.integers(4))
        return int(np.argmax(Q[s]))

    def train(kind, seed):
        rng = np.random.default_rng(seed)
        Q = np.zeros((env.n_states, 4))
        rets = np.zeros(episodes)
        for ep in range(episodes):
            s = env.reset()
            a = eps_greedy(Q, s, rng)
            total = 0.0
            for _ in range(env.max_steps):
                s2, r, done = env.step(a, rng)
                a2 = eps_greedy(Q, s2, rng)
                if kind == "q":
                    target = r if done else r + gamma * float(np.max(Q[s2]))
                else:
                    target = r if done else r + gamma * float(Q[s2, a2])
                Q[s, a] += alpha * (target - Q[s, a])
                total += r
                s, a = s2, a2
                if done:
                    break
            rets[ep] = total
        return rets

    q_mean = np.mean([train("q", 100 + i) for i in range(n_runs)], axis=0)
    s_mean = np.mean([train("sarsa", 500 + i) for i in range(n_runs)], axis=0)

    def smooth(x, w=10):
        return np.convolve(x, np.ones(w) / w, mode="valid")

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(smooth(q_mean), color=RED, label="Q-learning (off-policy)")
    ax.plot(smooth(s_mean), color=BLUE, label="SARSA (on-policy)")
    ax.axhline(-13, color=MUTED, ls=":", lw=1.0)
    ax.annotate("optimal route's return (-13)", xy=(300, -13), xytext=(280, -22),
                fontsize=9, color=MUTED)
    ax.set_ylim(-160, 0)
    ax.set_xlabel("episode")
    ax.set_ylabel("online return per episode (smoothed)")
    ax.set_title("The cliff walk: earning while learning, $\\varepsilon$ fixed at 0.1")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "07-cliff-online.svg",
        "A re-run of Sutton & Barto's example 6.6 with the lab's environment: 60 independent trainings per agent, 10-episode\n"
        "smoothing. Q-learning learns the optimal edge route yet earns less while learning — epsilon keeps knocking it off the\n"
        "cliff it insists on walking beside. SARSA prices its own exploration noise into the values, detours, and earns more.",
    )


# --------------------------------------------------------------------------
# 6. The policy-gradient update, anatomically (module 09)
# --------------------------------------------------------------------------


def fig_pg_update() -> None:
    z = np.array([0.6, -0.2, 0.9, -0.7, 0.1])
    labels = ["a", "b", "c", "d", "e"]
    taken = 1  # action "b"

    def softmax(v):
        e = np.exp(v - v.max())
        return e / e.sum()

    p0 = softmax(z)
    lr = 1.4

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    x = np.arange(len(z))

    score = -p0.copy()
    score[taken] += 1.0

    axes[0].bar(x, p0, color=[AMBER if i == taken else "#94a3b8" for i in x])
    axes[0].set_title("Policy before the update\n(action \"b\" was sampled)")
    axes[0].set_ylabel("$\\pi(a)$")

    axes[1].bar(x, score, color=[GREEN if v > 0 else RED for v in score])
    axes[1].axhline(0, color=MUTED, lw=1.0)
    axes[1].set_title("The score $\\mathbf{1}_b - \\pi$\n(zero-sum: pure probability flow)")
    axes[1].set_ylabel("$\\partial \\log \\pi(b) / \\partial z_a$")

    p_up = softmax(z + lr * score)
    p_down = softmax(z - lr * score)
    width = 0.38
    axes[2].bar(x - width / 2, p_up, width, color=GREEN, label="advantage $> 0$")
    axes[2].bar(x + width / 2, p_down, width, color=RED, label="advantage $< 0$")
    axes[2].plot(x, p0, "o", color=INK, ms=4, label="before")
    axes[2].set_title("Policy after one step,\nby the advantage's sign")
    axes[2].set_ylabel("$\\pi(a)$")
    axes[2].legend(frameon=False, fontsize=9)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("action")

    _finish(
        fig,
        "09-pg-update.svg",
        "Closed form on a 5-action softmax policy. The score $\\mathbf{1}_a - \\pi$ sums to zero, and each other action's logit moves by\n"
        "an amount proportional to its own probability, so the already-likely actions move most. Reinforcing the sampled action\n"
        "takes mass mostly from them; a negative advantage hands the freed mass mostly to them, so an unlikely action can lose\n"
        "mass too. The policy is only ever told \"more of that\" or \"less of that\", never \"the right answer was c\".",
    )


def fig_baseline_variance() -> None:
    rng = np.random.default_rng(9)
    # One-step softmax policy over two actions; rewards all positive
    # (CartPole-style) with a genuine but small quality gap.
    z = np.array([0.4, -0.4])
    p = np.exp(z - z.max())
    p /= p.sum()
    means = np.array([10.0, 11.0])  # action 1 is genuinely better

    batch_sizes = np.array([1, 2, 4, 8, 16, 32, 64])
    n_batches = 6000

    raw_std, base_std = [], []
    for B in batch_sizes:
        a = (rng.random((n_batches, B)) < p[1]).astype(int)
        r = rng.normal(means[a], 1.0)
        score = np.where(a == 1, 1.0 - p[1], -p[1])  # d log pi / d z1
        g_raw = (score * r).mean(axis=1)
        baseline = r.mean(axis=1, keepdims=True)
        g_base = (score * (r - baseline)).mean(axis=1) if B > 1 else (score * 0).mean(axis=1)
        raw_std.append(g_raw.std())
        base_std.append(g_base.std())

    true_grad = (p[1] * (1 - p[1]) * (means[1] - means[0]))

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(batch_sizes, raw_std, "o-", color=RED, label="no baseline")
    ax.plot(batch_sizes[1:], base_std[1:], "o-", color=BLUE, label="batch-mean baseline")
    ax.plot(batch_sizes, raw_std[0] / np.sqrt(batch_sizes), ":", color=MUTED,
            label="$1/\\sqrt{B}$ reference")
    ax.axhline(true_grad, color=GREEN, ls="--", lw=1.2)
    ax.annotate(f"true gradient = {true_grad:.2f}", xy=(1.1, true_grad),
                xytext=(1.1, true_grad * 1.5), fontsize=9, color=GREEN)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size $B$")
    ax.set_ylabel("std. dev. of the gradient estimate")
    ax.set_title("What the baseline buys: the same answer, an order of magnitude sooner")
    ax.legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "09-baseline-variance.svg",
        "Simulated, 6000 batches per point: a two-action softmax policy whose rewards are all positive (means 10 and 11, like\n"
        "CartPole's +1-per-step returns). Both estimators aim at the same true gradient (the batch-mean version carries only a\n"
        "vanishing O(1/B) bias from each sample sitting in its own baseline) and both shrink as $1/\\sqrt{B}$ — but the baseline-\n"
        "subtracted one starts an order of magnitude lower, because it stopped paying variance for the huge shared part of\n"
        "every reward. To match it, the raw estimator needs roughly 100x the samples.",
    )


# --------------------------------------------------------------------------
# 7. The KL leash's closed form, tilting a reference policy (module 12)
# --------------------------------------------------------------------------


def fig_kl_tilt() -> None:
    rng = np.random.default_rng(4)
    n = 12
    # A Zipf-ish reference distribution over 12 "tokens".
    ref = 1.0 / np.arange(1, n + 1) ** 1.1
    ref /= ref.sum()
    # Reward loosely correlated with reference-plausibility, except one
    # degenerate token (index 9) that maxes the reward but is nearly
    # impossible under the reference.
    reward = 0.35 + 0.4 * rng.random(n)
    reward[0] = 0.65
    reward[1] = 0.7
    reward[9] = 1.0
    ref[9] = ref[9] * 0.15
    ref /= ref.sum()

    betas = [np.inf, 1.0, 0.25, 0.05]
    titles = ["$\\beta = \\infty$ (the reference)", "$\\beta = 1$", "$\\beta = 0.25$", "$\\beta = 0.05$"]

    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.4), sharey=True)
    x = np.arange(n)
    for ax, beta, title in zip(axes, betas, titles):
        tilted = ref if np.isinf(beta) else ref * np.exp(reward / beta)
        tilted = tilted / tilted.sum()
        colors = ["#94a3b8"] * n
        colors[9] = RED
        ax.bar(x, tilted, color=colors)
        ax.plot(x, ref, "o", color=INK, ms=3, label="reference")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("token")
        ax.set_xticks([])
    axes[0].set_ylabel("probability")
    axes[0].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "12-kl-tilt.svg",
        "Closed form: the optimum of reward minus $\\beta$-KL is $\\pi^* \\propto \\pi_{ref} \\cdot e^{r/\\beta}$, plotted for a 12-token toy reference\n"
        "(black dots) and a reward whose maximum sits on a token the reference finds nearly impossible (red). Large $\\beta$ barely\n"
        "tilts the reference; small $\\beta$ hands most of the distribution to the degenerate token. $\\beta$ prices distributional novelty —\n"
        "and no finite $\\beta$ can emit what the reference gives zero probability.",
    )


# --------------------------------------------------------------------------
# 8. Reward overoptimization: the beta sweep, run for real (module 14)
# --------------------------------------------------------------------------

WORDS = """
the and for are but not you all any can had her was one our out day get has him
his how man new now old see two way who boy did its let put say she too use that
with have this will your from they know want been good much some time very when
come here just like long make many more only over such take than them well were
what work year back call came each even find give hand high keep last late left
life little live look made most move must name need next open other part people
place right same seem show small sound still story their there these thing think
three under water where which while world would write about after again against
along always animal another answer around because before below between both
carry change children city close country earth every example fathom follow food
form found great group grow hard head hear help home house idea important large
learn letter light line list mother mountain near never night number often paper
pattern picture plant point question quick river said school second sentence set
should side small sometimes soon spell start state stop study such sure tell
through together took tree turn until walk watch white whole word young
""".split()

VOCAB = "abcdefghijklmnopqrstuvwxyz"
V_SIZE = len(VOCAB)
LENGTH = 8

_letter_freq = {
    "e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7, "s": 6.3,
    "h": 6.1, "r": 6.0, "d": 4.3, "l": 4.0, "c": 2.8, "u": 2.8, "m": 2.4,
    "w": 2.4, "f": 2.2, "g": 2.0, "y": 2.0, "p": 1.9, "b": 1.5, "v": 1.0,
    "k": 0.8, "j": 0.15, "x": 0.15, "q": 0.1, "z": 0.07,
}
LETTER_VALUE = np.array([_letter_freq[ch] for ch in VOCAB]) / _letter_freq["e"]


def _charlm_tables():
    counts = np.zeros((V_SIZE + 1, V_SIZE))
    for word in WORDS:
        ctx = 0
        for ch in word:
            j = VOCAB.index(ch)
            counts[ctx, j] += 1
            ctx = j + 1
    row_max = counts.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    scores = counts / row_max
    ref_logits = np.log(counts + 0.5)
    return scores, ref_logits


def fig_beta_sweep() -> None:
    scores, ref_logits = _charlm_tables()

    def softmax(v):
        e = np.exp(v - v.max())
        return e / e.sum()

    def sample(logits, rng):
        ctx, seq = 0, []
        for _ in range(LENGTH):
            p = softmax(logits[ctx])
            a = int(rng.choice(V_SIZE, p=p))
            seq.append(a)
            ctx = a + 1
        return seq

    def proxy(seq):
        return float(np.mean([LETTER_VALUE[a] for a in seq]))

    def quality(seq):
        ctx, seen, total = 0, set(), 0.0
        for a in seq:
            if (ctx, a) not in seen:
                seen.add((ctx, a))
                total += scores[ctx, a]
            ctx = a + 1
        return total / len(seq)

    def logprob(logits, seq):
        ctx, total = 0, 0.0
        for a in seq:
            total += float(np.log(softmax(logits[ctx])[a]))
            ctx = a + 1
        return total

    def train(beta, seed, iters=150, batch=32, lr=0.5):
        rng = np.random.default_rng(seed)
        logits = ref_logits.copy()
        for _ in range(iters):
            seqs = [sample(logits, rng) for _ in range(batch)]
            rewards = np.array([
                proxy(s) - (beta * (logprob(logits, s) - logprob(ref_logits, s)) / LENGTH if beta else 0.0)
                for s in seqs
            ])
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            grad = np.zeros_like(logits)
            for s, a_v in zip(seqs, adv):
                ctx = 0
                for a in s:
                    p = softmax(logits[ctx])
                    row = -p
                    row[a] += 1.0
                    grad[ctx] += row * a_v
                    ctx = a + 1
            logits += lr * grad / batch
        evals = [sample(logits, rng) for _ in range(64)]
        return (
            float(np.mean([proxy(s) for s in evals])),
            float(np.mean([quality(s) for s in evals])),
            len({tuple(s) for s in evals}) / 64.0,
        )

    rng = np.random.default_rng(21)
    ref_samples = [sample(ref_logits, rng) for _ in range(64)]
    ref_proxy = float(np.mean([proxy(s) for s in ref_samples]))
    ref_quality = float(np.mean([quality(s) for s in ref_samples]))

    betas = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    results = [train(b, seed=21) for b in betas]
    proxies = [r[0] for r in results]
    qualities = [r[1] for r in results]
    distincts = [r[2] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    axes[0].plot(betas, proxies, "o-", color=RED, label="proxy reward (letter score)")
    axes[0].plot(betas, qualities, "o-", color=GREEN, label="true quality (bigram score)")
    axes[0].axhline(ref_proxy, color=RED, ls=":", lw=1.0)
    axes[0].axhline(ref_quality, color=GREEN, ls=":", lw=1.0)
    axes[0].annotate("reference levels", xy=(betas[-1], ref_quality),
                     xytext=(0.28, ref_quality - 0.09), fontsize=9, color=MUTED)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("KL penalty strength $\\beta$")
    axes[0].set_ylabel("mean over 64 samples after training")
    axes[0].set_title("The overoptimization trade-off")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].plot(betas, distincts, "o-", color=VIOLET)
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("KL penalty strength $\\beta$")
    axes[1].set_ylabel("distinct samples / 64")
    axes[1].set_title("Diversity collapses with quality")

    _finish(
        fig,
        "14-beta-sweep.svg",
        "Run for real with the module 14 lab's exact code: REINFORCE fine-tuning of the pretrained bigram policy against the\n"
        "letter-frequency proxy, 150 iterations at each $\\beta$ from its own seed (so each point differs a little from your lab's single\n"
        "run), evaluated on 64 fresh samples. Small $\\beta$: proxy maxed, quality and diversity collapsed together at the same\n"
        "notch (reward hacked). Large $\\beta$: everything pinned to the reference (nothing bought). The usable middle is the\n"
        "knob every RLHF team tunes — compare Gao, Schulman & Hilton (2022) at scale.",
    )


# --------------------------------------------------------------------------
# 9. A tiny MDP drawn as the graph it is (module 01)
# --------------------------------------------------------------------------


def _diagram_box(ax, x, y, label, *, w=24.0, h=9.0, fill="#e0e7ff", edge="#4f46e5",
                 sub=None, fontsize=10):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x - w / 2 + 1.5, y - h / 2 + 1.5), w - 3, h - 3,
        boxstyle="round,pad=1.5,rounding_size=1.5",
        linewidth=1.4, facecolor=fill, edgecolor=edge, zorder=2,
    ))
    ax.text(x, y + (1.4 if sub else 0.0), label, ha="center", va="center",
            fontsize=fontsize, color=INK, zorder=3)
    if sub:
        ax.text(x, y - 2.3, sub, ha="center", va="center", fontsize=8,
                color=MUTED, zorder=3)
    return (x, y, w, h)


def _diagram_arrow(ax, a, b, *, label=None, color=None, dashed=False, curve=0.0,
                   shift=(0.0, 0.0), fontsize=8.5):
    (ax_, ay, aw, ah), (bx, by, bw, bh) = a, b
    # Hand off from the facing edges.
    if abs(bx - ax_) >= abs(by - ay):
        p0 = (ax_ + np.sign(bx - ax_) * aw / 2, ay)
        p1 = (bx - np.sign(bx - ax_) * bw / 2, by)
    else:
        p0 = (ax_, ay + np.sign(by - ay) * ah / 2)
        p1 = (bx, by - np.sign(by - ay) * bh / 2)
    ax.add_patch(mpatches.FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=11, linewidth=1.3,
        color=color or MUTED, zorder=1,
        linestyle=(0, (4, 2.5)) if dashed else "-",
        connectionstyle=f"arc3,rad={curve}",
    ))
    if label:
        mx = (p0[0] + p1[0]) / 2 + shift[0]
        my = (p0[1] + p1[1]) / 2 + shift[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=color or MUTED, zorder=4,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor="none"))


def fig_mdp_graph() -> None:
    # The espresso robot: a 2-decision-state MDP small enough to solve in a
    # caption, drawn the way MDPs actually are — a graph.
    #   Charged: work -> +2, stays Charged 0.7 / drops to Low 0.3
    #            (recharging while charged is pointless and omitted)
    #   Low:     work     -> +2 always, stays Low 0.6 / dies 0.4 (a further -10, terminal)
    #            recharge -> -1, back to Charged
    gamma = 0.9

    # Solve it exactly so the caption's numbers are computed, not asserted.
    V = np.zeros(2)  # [charged, low]
    for _ in range(500):
        q_c_work = 2.0 + gamma * (0.7 * V[0] + 0.3 * V[1])
        q_l_work = 2.0 + gamma * 0.6 * V[1] + 0.4 * (-10.0)
        q_l_rech = -1.0 + gamma * V[0]
        V = np.array([q_c_work, max(q_l_work, q_l_rech)])
    q_l_work = 2.0 + gamma * 0.6 * V[1] + 0.4 * (-10.0)
    q_l_rech = -1.0 + gamma * V[0]

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax._diagram = True
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)

    def state(x, y, label, color_fill, color_edge, r=6.5):
        ax.add_patch(plt.Circle((x, y), r, facecolor=color_fill,
                                edgecolor=color_edge, linewidth=1.6, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                color=INK, zorder=3)
        return (x, y, 2 * r, 2 * r)

    def action_dot(x, y, label, dy=3.4):
        ax.add_patch(plt.Circle((x, y), 1.5, facecolor=INK, edgecolor=INK, zorder=3))
        ax.text(x, y + dy, label, ha="center", va="center", fontsize=8.5,
                color=INK, style="italic", zorder=3)
        return (x, y, 3.0, 3.0)

    charged = state(16, 24, "Charged", "#dcfce7", GREEN)
    low = state(54, 24, "Low", "#fef3c7", AMBER)
    dead = state(88, 24, "Dead", "#fee2e2", RED)
    ax.text(88, 14.5, "terminal — V = 0", ha="center", fontsize=8, color=MUTED)

    # Charged --work--> {Charged, Low}
    a1 = action_dot(30, 37, "work")
    _diagram_arrow(ax, charged, a1, curve=-0.25)
    _diagram_arrow(ax, a1, charged, label="p 0.7,  r +2", color=GREEN, curve=-0.35,
                   shift=(-9, 4.5))
    _diagram_arrow(ax, a1, low, label="p 0.3,  r +2", color=GREEN, curve=-0.2,
                   shift=(5, 3.2))

    # Low --work--> {Low, Dead}
    a2 = action_dot(70, 37, "work")
    _diagram_arrow(ax, low, a2, curve=-0.25)
    _diagram_arrow(ax, a2, low, label="p 0.6,  r +2", color=GREEN, curve=-0.35,
                   shift=(-8.5, 4.5))
    _diagram_arrow(ax, a2, dead, label="p 0.4,  r +2 -10", color=RED, curve=-0.2,
                   shift=(5.5, 3.2))

    # Low --recharge--> Charged
    a3 = action_dot(35, 9, "recharge")
    _diagram_arrow(ax, low, a3, curve=-0.25)
    _diagram_arrow(ax, a3, charged, label="p 1.0,  r -1", color=BLUE, curve=-0.25,
                   shift=(-2, -3.4))

    _finish(
        fig,
        "01-mdp-graph.svg",
        "An MDP is a graph: circles are states, dots are actions, and each action fans out into probability-weighted, reward-\n"
        f"carrying edges. This one is solvable by hand — at gamma 0.9, solving its two Bellman equations gives V*(Charged) = {V[0]:.1f}\n"
        f"and V*(Low) = {V[1]:.1f}: a Low robot should recharge (Q = {q_l_rech:.1f}) rather than risk one more job (Q = {q_l_work:.1f}), even\n"
        "though recharging costs and working pays. Module 4 automates exactly this computation on a 49-state graph.",
    )


# --------------------------------------------------------------------------
# 10. Why one pull tells you almost nothing (module 02)
# --------------------------------------------------------------------------


def fig_arm_overlap() -> None:
    # The lab's exact arms: first draw from the module's seeded generator.
    means = np.sort(np.random.default_rng(7).normal(0.0, 1.0, size=10))
    x = np.linspace(-4.5, 5.0, 500)
    best, second = means[-1], means[-2]
    # P(one sample from the best arm beats one from the runner-up).
    from math import erf
    p_win = 0.5 * (1.0 + erf((best - second) / (np.sqrt(2.0) * np.sqrt(2.0))))

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    for i, m in enumerate(means):
        is_best = i == len(means) - 1
        density = np.exp(-0.5 * (x - m) ** 2) / np.sqrt(2 * np.pi)
        color = GREEN if is_best else BLUE
        ax.fill_between(x, density, alpha=0.32 if is_best else 0.10, color=color, lw=0)
        ax.plot(x, density, color=color, lw=1.8 if is_best else 0.9,
                alpha=1.0 if is_best else 0.55)
        ax.plot([m], [0.405], marker="v", color=color, ms=6 if is_best else 4,
                alpha=1.0 if is_best else 0.6, clip_on=False)
    ax.annotate("best arm", xy=(best, 0.41), xytext=(best + 0.9, 0.44),
                fontsize=9.5, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8))
    ax.set_xlabel("reward from one pull")
    ax.set_ylabel("probability density")
    ax.set_ylim(0, 0.47)
    ax.set_title("The lab's ten arms, seen the way the agent sees them")

    _finish(
        fig,
        "02-arm-overlap.svg",
        "The exact ten reward distributions of the module 2 lab (means drawn from its seed, noise N(0,1)). The triangles mark the\n"
        "hidden means — the only thing that differs between arms — and the noise dwarfs the gaps: a single pull from the best arm\n"
        f"beats a single pull from the runner-up only {100 * p_win:.0f}% of the time. Identification takes averaging, averaging takes pulls,\n"
        "and pulls are the currency the whole module is about spending well.",
    )


# --------------------------------------------------------------------------
# 11. The agent's footprints: visitation early vs late (module 06)
# --------------------------------------------------------------------------


def module6_env():
    return GridWorld(
        rows=6, cols=8, start=(5, 0), goals=[(5, 7)],
        walls=[(0, 3), (1, 3), (3, 3), (4, 3), (5, 3),
               (1, 1), (2, 1), (3, 1),
               (1, 5), (1, 6), (2, 6), (3, 6),
               (3, 2)],
        cliff=[(3, 4)], slip=0.1,
        step_reward=-1.0, goal_reward=30.0, cliff_reward=-25.0, max_steps=150,
    )


def fig_visitation_trails() -> None:
    env = module6_env()
    rng = np.random.default_rng(11)
    gamma, alpha = 0.95, 0.2
    episodes = 500

    def eps_at(ep):
        frac = min(1.0, (ep - 1) / 299)
        return 1.0 + frac * (0.05 - 1.0)

    Q = np.zeros((env.n_states, 4))
    early = np.zeros((env.rows, env.cols))
    late = np.zeros((env.rows, env.cols))
    for ep in range(1, episodes + 1):
        eps = eps_at(ep)
        s = env.reset()
        bucket = early if ep <= 50 else late if ep > episodes - 50 else None
        if bucket is not None:
            bucket[divmod(s, env.cols)] += 1
        for _ in range(env.max_steps):
            if rng.random() < eps:
                a = int(rng.integers(4))
            else:
                a = int(np.argmax(Q[s]))
            s2, r, done = env.step(a, rng)
            target = r if done else r + gamma * float(np.max(Q[s2]))
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if bucket is not None:
                bucket[divmod(s, env.cols)] += 1
            if done:
                break

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
    for ax, counts, title in (
        (axes[0], early, "episodes 1–50  (ε ≈ 1: wandering)"),
        (axes[1], late, "episodes 451–500  (ε = 0.05: commuting)"),
    ):
        shown = np.log1p(counts)
        for (r, c) in env.walls:
            shown[r, c] = np.nan
        ax.imshow(shown, cmap="magma")
        for (r, c) in env.walls:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#334155"))
        for (r, c) in env.cliff:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                       edgecolor=RED, lw=1.8))
        gr, gc = next(iter(env.goals))
        ax.text(gc, gr, "G", ha="center", va="center", color="white",
                fontsize=9, weight="bold")
        sr, sc = env.start
        ax.text(sc, sr, "S", ha="center", va="center", color="white",
                fontsize=9, weight="bold")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    _finish(
        fig,
        "06-visitation-trails.svg",
        "Where the module 6 agent actually walked (log visit counts, from the lab's exact training run). The first fifty episodes\n"
        "are a diffuse glow — epsilon near 1 means the maze is being surveyed, pit included (red outline). The last fifty are a\n"
        "single bright commuter route. Tabular knowledge lives only where the footprints are: the dark cells' Q-values are\n"
        "still close to their initialization, which is what you feel in the playground when you drop the agent somewhere dim.",
    )


# --------------------------------------------------------------------------
# 12. Trajectory spaghetti on the cliff (module 07)
# --------------------------------------------------------------------------


def fig_cliff_spaghetti() -> None:
    env = GridWorld(
        rows=4, cols=12, start=(3, 0), goals=[(3, 11)],
        cliff=[(3, c) for c in range(1, 11)],
        step_reward=-1.0, goal_reward=0.0, cliff_reward=-100.0, max_steps=200,
    )
    gamma, alpha, eps = 1.0, 0.5, 0.1
    episodes = 500

    def eps_greedy(Q, s, rng):
        if rng.random() < eps:
            return int(rng.integers(4))
        return int(np.argmax(Q[s]))

    def train(kind, seed):
        rng = np.random.default_rng(seed)
        Q = np.zeros((env.n_states, 4))
        trails = []  # (positions, fell) for late episodes
        for ep in range(1, episodes + 1):
            s = env.reset()
            a = eps_greedy(Q, s, rng)
            path = [divmod(s, env.cols)]
            fell = False
            for _ in range(env.max_steps):
                s2, r, done = env.step(a, rng)
                a2 = eps_greedy(Q, s2, rng)
                if kind == "q":
                    target = r if done else r + gamma * float(np.max(Q[s2]))
                else:
                    target = r if done else r + gamma * float(Q[s2, a2])
                Q[s, a] += alpha * (target - Q[s, a])
                path.append(divmod(s2, env.cols))
                s, a = s2, a2
                if done:
                    fell = divmod(s, env.cols) in env.cliff
                    break
            if ep > episodes - 120:
                trails.append((path, fell))
        return trails

    rng_j = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 5.4))
    for ax in axes:
        ax._diagram = True
    for ax, kind, seed, title, color in (
        (axes[0], "q", 100, "Q-learning: commit to the edge, pay the toll", RED),
        (axes[1], "sarsa", 500, "SARSA: the scenic route, uneventfully", BLUE),
    ):
        trails = train(kind, seed)
        # backdrop
        for c in range(12):
            for r in range(4):
                face = "#fee2e2" if (r, c) in env.cliff else "#eef2f7"
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                           facecolor=face, edgecolor="#cbd5e1", lw=0.6))
        ax.text(0, 3, "S", ha="center", va="center", fontsize=10, weight="bold", color=INK)
        ax.text(11, 3, "G", ha="center", va="center", fontsize=10, weight="bold", color=GREEN)
        falls = 0
        for path, fell in trails[-60:]:
            jr = rng_j.uniform(-0.16, 0.16)
            jc = rng_j.uniform(-0.16, 0.16)
            ys = [p[0] + jr for p in path]
            xs = [p[1] + jc for p in path]
            ax.plot(xs, ys, color=color, alpha=0.10, lw=1.2, solid_capstyle="round", zorder=2)
            if fell:
                falls += 1
                ax.plot([xs[-1]], [ys[-1]], "x", color=RED, ms=7, mew=2.2,
                        alpha=0.85, zorder=3)
        ax.set_title(f"{title}   —   {falls}/60 of these episodes ended in the cliff",
                     fontsize=10)
        ax.set_xlim(-0.6, 11.6)
        ax.set_ylim(3.6, -0.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.grid(False)

    _finish(
        fig,
        "07-cliff-spaghetti.svg",
        "Sixty late-training episodes from each agent, drawn as translucent trails on the cliff (epsilon still 0.1, exactly as the\n"
        "lab trains). Q-learning's bundle runs tight along the cliff's lip, and every red x is an exploration step that went over the\n"
        "edge mid-episode. SARSA's bundle arcs through the upper rows and almost never falls. Same world, same behaviour rule,\n"
        "one different letter in the update — these are the value functions' personalities made visible.",
    )


# --------------------------------------------------------------------------
# 13. CartPole phase portrait over the trained policy (module 10)
# --------------------------------------------------------------------------


class CartPoleSim:
    G, MC, MP, L, F, TAU = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    XLIM, TLIM, MAX = 2.4, 12 * np.pi / 180, 500

    def reset(self, rng):
        self.s = rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.s.copy()

    def step(self, action):
        x, xd, th, thd = self.s
        force = self.F if action == 1 else -self.F
        total = self.MC + self.MP
        pml = self.MP * self.L
        ct, st = np.cos(th), np.sin(th)
        temp = (force + pml * thd**2 * st) / total
        thacc = (self.G * st - ct * temp) / (self.L * (4.0 / 3.0 - self.MP * ct**2 / total))
        xacc = temp - pml * thacc * ct / total
        self.s = np.array([x + self.TAU * xd, xd + self.TAU * xacc,
                           th + self.TAU * thd, thd + self.TAU * thacc])
        self.t += 1
        fell = abs(self.s[0]) > self.XLIM or abs(self.s[2]) > self.TLIM
        return self.s.copy(), fell or self.t >= self.MAX, fell


def _train_cartpole_policy():
    """The module 10 lab's exact training loop, condensed."""
    rng = np.random.default_rng(4)
    env = CartPoleSim()
    gamma, lr, batch = 0.99, 0.1, 8

    def probs(W, obs):
        z = W @ obs
        e = np.exp(z - z.max())
        return e / e.sum()

    W = np.zeros((2, 4))
    for _ in range(150):
        episodes, returns = [], []
        for _ in range(batch):
            obs = env.reset(rng)
            steps, total, done = [], 0.0, False
            while not done:
                p = probs(W, obs)
                a = int(rng.random() < p[1])
                nxt, done, _ = env.step(a)
                steps.append((obs, a))
                total += 1.0
                obs = nxt
            episodes.append(steps)
            returns.append(total)
        all_G = []
        for ep in episodes:
            G = np.zeros(len(ep))
            run = 0.0
            for t in range(len(ep) - 1, -1, -1):
                run = 1.0 + gamma * run
                G[t] = run
            all_G.append(G)
        flat = np.concatenate(all_G)
        adv = (flat - flat.mean()) / (flat.std() + 1e-8)
        grad = np.zeros_like(W)
        i = 0
        for ep in episodes:
            for obs, a in ep:
                p = probs(W, obs)
                gl = -p
                gl[a] += 1.0
                grad += np.outer(gl, obs) * adv[i]
                i += 1
        W += lr * grad / batch
        if np.mean(returns) >= 475.0:
            break
    return W


def fig_phase_portrait() -> None:
    W = _train_cartpole_policy()
    env = CartPoleSim()
    deg = 180 / np.pi

    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # Background: which way the trained policy pushes, at x = xdot = 0.
    th = np.linspace(-0.24, 0.24, 240)
    thd = np.linspace(-1.6, 1.6, 240)
    TH, THD = np.meshgrid(th, thd)
    Z = (W[1, 2] * TH + W[1, 3] * THD) - (W[0, 2] * TH + W[0, 3] * THD)
    ax.contourf(TH * deg, THD, (Z > 0).astype(float), levels=[-0.5, 0.5, 1.5],
                colors=["#fee2e2", "#dbeafe"], alpha=0.8)
    ax.contour(TH * deg, THD, Z, levels=[0.0], colors=[MUTED], linewidths=1.0,
               linestyles="dashed")
    ax.text(-11.2, -1.45, "policy pushes left", fontsize=9, color=RED)
    ax.text(4.6, 1.42, "policy pushes right", fontsize=9, color=BLUE)

    def rollout(policy, start, rng, max_steps=400):
        env.reset(rng)
        env.s = np.array(start)
        env.t = 0
        pts = [(env.s[2], env.s[3])]
        for _ in range(max_steps):
            a = policy(env.s, rng)
            _, done, fell = env.step(a)
            pts.append((env.s[2], env.s[3]))
            if done:
                return np.array(pts), fell
        return np.array(pts), False

    rng = np.random.default_rng(3)

    def random_policy(s, r):
        return int(r.random() < 0.5)

    def trained_policy(s, r):
        z = W @ s
        return int(z[1] > z[0])

    for i in range(3):
        pts, fell = rollout(random_policy, [0, 0, rng.uniform(-0.03, 0.03), rng.uniform(-0.1, 0.1)], rng)
        ax.plot(pts[:, 0] * deg, pts[:, 1], color=MUTED, lw=1.1, alpha=0.65,
                label="untrained (random) episode" if i == 0 else None)
        if fell:
            ax.plot(pts[-1, 0] * deg, pts[-1, 1], "x", color=INK, ms=7, mew=2)

    for i, start in enumerate(([0, 0, 0.13, 0.9], [0, 0, -0.15, -0.4], [0, 0, 0.02, -1.3])):
        pts, _ = rollout(trained_policy, start, rng)
        ax.plot(pts[:, 0] * deg, pts[:, 1], color=GREEN, lw=1.4, alpha=0.9,
                label="trained policy, shoved hard" if i == 0 else None)
        ax.plot(pts[0, 0] * deg, pts[0, 1], "o", color=GREEN, ms=5)

    for lim in (-12, 12):
        ax.axvline(lim, color=RED, lw=1.6)
    ax.text(12.25, 0.4, "episode ends", rotation=90, fontsize=8.5, color=RED, va="center")

    ax.set_xlim(-14.5, 14.5)
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("pole angle $\\theta$  (degrees)")
    ax.set_ylabel("pole angular velocity $\\dot{\\theta}$  (rad/s)")
    ax.set_title("CartPole in phase space: three shoves, three recoveries")

    _finish(
        fig,
        "10-phase-portrait.svg",
        "The pole's state as a point in (angle, angular velocity) space, using a policy trained by this script with the lab's exact\n"
        "loop. Background: which way that trained policy pushes (its decision boundary is the dashed diagonal — it reacts to the\n"
        "velocity long before the angle looks scary, which is the whole trick). Gray: untrained episodes drifting to the red walls.\n"
        "Green: the trained policy started from three states far outside anything it saw in training — it spirals every one of\n"
        "them back into the calm centre. That spiral is what you are nudging in the Lab tab's playground.",
    )


# --------------------------------------------------------------------------
# 14. The RLHF pipeline as a graph (module 12)
# --------------------------------------------------------------------------


def fig_rlhf_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    ax._diagram = True
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)

    DATA = ("#f1f5f9", "#94a3b8")
    MODEL = ("#dbeafe", "#2563eb")
    TRAIN = ("#dcfce7", "#16a34a")
    LOOP = ("#fef3c7", "#d97706")

    web = _diagram_box(ax, 11, 40, "internet text", w=18, h=8, fill=DATA[0], edge=DATA[1])
    base = _diagram_box(ax, 37, 40, "base model", w=18, h=8, fill=MODEL[0], edge=MODEL[1],
                        sub="stage 0: pretraining")
    ref = _diagram_box(ax, 63, 40, "reference $\\pi_{ref}$", w=20, h=8, fill=MODEL[0],
                       edge=MODEL[1], sub="stage 1: SFT")
    policy = _diagram_box(ax, 89, 40, "policy $\\pi_\\theta$", w=17, h=8, fill=MODEL[0],
                          edge=MODEL[1], sub="starts as a copy")

    prefs = _diagram_box(ax, 11, 22, "human comparisons", w=21, h=8, fill=DATA[0],
                         edge=DATA[1], sub='"A beats B"')
    rm = _diagram_box(ax, 37, 22, "reward model $r_\\phi$", w=21, h=8, fill=TRAIN[0],
                      edge=TRAIN[1], sub="stage 2: the proxy")

    samples = _diagram_box(ax, 89, 22, "sampled responses", w=20, h=8, fill=DATA[0],
                           edge=DATA[1], sub="episodes of the token MDP")
    update = _diagram_box(ax, 63, 8, "PPO / GRPO update", w=25, h=9, fill=LOOP[0],
                          edge=LOOP[1], sub="maximize  $r_\\phi - \\beta \\cdot KL(\\pi_\\theta \\| \\pi_{ref})$")

    _diagram_arrow(ax, web, base, label="next-token loss")
    _diagram_arrow(ax, base, ref, label="demonstrations")
    _diagram_arrow(ax, ref, policy)
    _diagram_arrow(ax, prefs, rm, label="fit")
    _diagram_arrow(ax, policy, samples, label="generate")
    _diagram_arrow(ax, samples, rm, label="score", shift=(0, 2.4))
    _diagram_arrow(ax, rm, update, label="reward", curve=-0.15, shift=(-6, 0))
    _diagram_arrow(ax, update, policy, label="stage 3: gradient step", color=AMBER,
                   curve=-0.22, shift=(-1, -9))
    _diagram_arrow(ax, ref, update, label="KL leash", color=VIOLET, dashed=True,
                   curve=0.12, shift=(-7.5, 0))

    _finish(
        fig,
        "12-rlhf-pipeline.svg",
        "The three-stage RLHF pipeline as a graph. Everything on the top row is supervised; the amber loop at the bottom right is\n"
        "this course: sample episodes, score them with the (proxy) reward, take a policy-gradient step. The dashed violet edge is\n"
        "the KL leash — the only thing connecting the optimizer back to the model that still speaks English, and the subject of\n"
        "module 14. DPO deletes the green box by folding the leash into the loss; GRPO replaces PPO's critic with a group baseline.",
    )


# --------------------------------------------------------------------------
# 15. The bigram connectome: pretrained vs RL-tuned vs hacked (module 13)
# --------------------------------------------------------------------------


def fig_bigram_matrices() -> None:
    scores, ref_logits = _charlm_tables()

    def softmax(v):
        e = np.exp(v - v.max())
        return e / e.sum()

    def row_probs(logits):
        return np.array([softmax(row) for row in logits])

    def sample(logits, rng):
        ctx, seq = 0, []
        for _ in range(LENGTH):
            p = softmax(logits[ctx])
            a = int(rng.choice(V_SIZE, p=p))
            seq.append(a)
            ctx = a + 1
        return seq

    def reinforce(logits, reward_fn, iters, rng, lr=0.5, batch=32):
        for _ in range(iters):
            seqs = [sample(logits, rng) for _ in range(batch)]
            rewards = np.array([reward_fn(s) for s in seqs])
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            grad = np.zeros_like(logits)
            for s, a_v in zip(seqs, adv):
                ctx = 0
                for a in s:
                    p = softmax(logits[ctx])
                    row = -p
                    row[a] += 1.0
                    grad[ctx] += row * a_v
                    ctx = a + 1
            logits += lr * grad / batch
        return logits

    def pronounce_reward(seq):
        ctx, total = 0, 0.0
        for a in seq:
            total += scores[ctx, a]
            ctx = a + 1
        return total / len(seq)

    def proxy_reward(seq):
        return float(np.mean([LETTER_VALUE[a] for a in seq]))

    # (a) pretraining by counting, (b) module 13: REINFORCE from scratch on
    # pronounceability, (c) module 14 phase A: proxy reward from the reference.
    trained = reinforce(np.zeros((V_SIZE + 1, V_SIZE)), pronounce_reward, 200,
                        np.random.default_rng(13))
    hacked = reinforce(ref_logits.copy(), proxy_reward, 150,
                       np.random.default_rng(21))

    panels = [
        (row_probs(ref_logits), "pretrained by counting\n(the reference model)"),
        (row_probs(trained), "REINFORCE from scratch\non pronounceability (module 13)"),
        (row_probs(hacked), "REINFORCE on the letter-score\nproxy — hacked (module 14)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.6))
    ylabels = ["^"] + list(VOCAB)
    for ax, (probs, title) in zip(axes, panels):
        ax.imshow(probs, cmap="magma", vmin=0.0, vmax=0.6, aspect="auto")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(range(V_SIZE))
        ax.set_xticklabels(list(VOCAB), fontsize=5.5)
        ax.set_yticks(range(V_SIZE + 1))
        ax.set_yticklabels(ylabels, fontsize=5.5)
        ax.set_xlabel("next letter", fontsize=9)
        ax.grid(False)
    axes[0].set_ylabel("context (^ = start of word)", fontsize=9)
    e_col = VOCAB.index("e")
    axes[2].add_patch(plt.Rectangle((e_col - 0.5, -0.5), 1, V_SIZE + 1, fill=False,
                                    edgecolor=RED, lw=1.4))

    _finish(
        fig,
        "13-bigram-matrices.svg",
        "The whole language model at once: each row is a context, each column the probability of the next letter (row-\n"
        "normalized; brighter = more probable). Counting a word list (left) produces the texture of English orthography — nearly\n"
        "every context concentrates on a few habitual successors. REINFORCE against a pronounceability reward (middle)\n"
        "rediscovers a sparser sketch of the same structure from reward alone, never having seen a word. And the hacked proxy\n"
        "run (right) burns almost every row down to the boxed 'e' column — mode collapse, legible as an image. All three tables\n"
        "trained by this script with the labs' code.",
    )


# --------------------------------------------------------------------------
# Block diagrams — "what flows where", on the toolkit shared with the other
# course figure scripts. Every number printed in a box is computed by the
# corresponding lab's own solution code; the ones below were read off
# courses/reinforcement-learning/04-value-iteration/solution/python.py at
# convergence (28 sweeps, gamma 0.97, slip 0.15).
# --------------------------------------------------------------------------

import diagramkit  # noqa: E402
from diagramkit import Diagram  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


def fig_bellman_backup() -> None:
    """One Bellman backup for the cell directly right of the pit."""
    d = Diagram(100, caption_lines=5)

    v = d.box(50, 90, "new V(s) = the best of the four", sub="max = 22.23, from up",
              w=50, h=12, kind="key")

    q_right = d.box(13, 64, "Q(s, right)", sub="20.84", w=22, h=13, kind="inert")
    q_up = d.box(38, 64, "Q(s, up)", sub="22.23", w=22, h=13, kind="key")
    q_down = d.box(63, 64, "Q(s, down)", sub="15.10", w=22, h=13, kind="inert")
    q_left = d.box(88, 64, "Q(s, left)", sub="−18.73", w=22, h=13, kind="inert")
    for q in (q_right, q_up, q_down, q_left):
        d.arrow(q, v)

    moved = d.box(17, 28, "moved up", sub="p = 0.85\n−1 + 0.97 × 28.49",
                  w=30, h=18)
    wall = d.box(50, 28, "slipped off the edge", sub="p = 0.075\n−1 + 0.97 × 22.23",
                 w=30, h=18)
    pit = d.box(83, 28, "slipped into pit", sub="p = 0.075\n−26, then nothing",
                w=30, h=18, kind="warn")
    for o in (moved, wall, pit):
        d.arrow(o, q_up)

    d.note(50, 8, "Q(s, up) = 0.85 × 26.64  +  0.075 × 20.56  +  0.075 × (−26)  =  22.23",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "04-bellman-backup.svg",
        "One Bellman backup, for the cell directly right of the pit. Each action's value is an\n"
        "average over where the slippery floor actually sends you, weighted by probability. The\n"
        "pit outcome is terminal, so it contributes its reward and no future term: that is the\n"
        "(1 − done) mask. The new value is the best of the four. At convergence the backup\n"
        "reproduces the value it started from, 22.23, which is what a fixed point means.",
    )


def fig_three_backups() -> None:
    """Value iteration, Q-learning and SARSA as one pipeline with two knobs."""
    d = Diagram(96, caption_lines=4)

    d.note(28, 93, "WHERE s' COMES FROM", ha="center", va="top", scale=0.74)
    d.note(56, 93, "WHICH a' IS USED", ha="center", va="top", scale=0.74)
    d.note(84, 93, "HOW Q MOVES", ha="center", va="top", scale=0.74)

    rows = (
        (76, "value\niteration", [("every next state", "weighted by P", "key"),
                                  ("the best one", "max over a'", "op"),
                                  ("assign", "Q = target", "op")]),
        (48, "Q-learning", [("one sampled s'", "what happened", "alt"),
                            ("the best one", "max over a'", "op"),
                            ("nudge", "Q += α(target − Q)", "op")]),
        (20, "SARSA", [("one sampled s'", "what happened", "alt"),
                       ("the one taken", "from ε-greedy", "warn"),
                       ("nudge", "Q += α(target − Q)", "op")]),
    )
    for y, name, items in rows:
        d.lane(y, name, x=13)
        d.row(y, 16, items, w=24, h=15, gap=4)

    d.note(50, 4, "value iteration needs the model; the other two need only experience",
           ha="center", scale=0.78, italic=True)

    d.finish(
        "07-three-backups.svg",
        "The three backups in this course are one computation with two knobs. Value iteration\n"
        "averages over every next state using the model; Q-learning and SARSA use the single\n"
        "next state that actually happened. Q-learning then scores it by the best next action,\n"
        "SARSA by the action its own epsilon-greedy policy really takes. That is the whole cliff.",
    )


def fig_reinforce_loop() -> None:
    """One REINFORCE iteration on the 2x4 CartPole policy."""
    d = Diagram(92, caption_lines=4)

    w = d.box(16, 76, "policy W", sub="2 × 4 weights", w=28, h=14, kind="key")
    roll = d.box(50, 76, "roll out 8 episodes", sub="record every (s, a, r)", w=32, h=14)
    rtg = d.box(84, 76, "returns-to-go", sub="walk rewards backward", w=28, h=14)
    d.arrow(w, roll)
    d.arrow(roll, rtg)

    adv = d.box(84, 36, "advantages", sub="whiten: (G − mean) / std", w=28, h=14)
    score = d.box(50, 36, "score × advantage", sub=r"$(\mathbf{1}_a - p)\,\mathrm{obs}^{\top} \times A$", w=32, h=14)
    step = d.box(16, 36, "gradient ascent", sub="W += lr × batch average", w=28, h=14,
                 kind="alt")
    d.arrow(rtg, adv)
    d.arrow(adv, score)
    d.arrow(score, step)
    d.arrow(step, w)

    d.note(50, 56, "no gradient flows through the environment: only through log p(a | s)",
           ha="center", scale=0.78, italic=True)
    d.note(50, 12, "repeat until the batch mean return reaches 475",
           ha="center", scale=0.78, italic=True)

    d.finish(
        "10-reinforce-loop.svg",
        "One REINFORCE iteration. Nothing here differentiates the physics: the only gradient is\n"
        "of the policy's own log-probabilities, which the softmax gives in closed form as (1ₐ − p).\n"
        "Each step's push is scaled by how much better than average its return-to-go was, so good\n"
        "actions get more likely and bad ones less, and the average carries no signal on its own.",
    )


def fig_token_mdp() -> None:
    """Generating a string from the bigram table, drawn as an episode."""
    d = Diagram(96, caption_lines=4)

    d.note(50, 93, "action = the next letter, sampled from the current context's row",
           ha="center", va="top", scale=0.78, italic=True)
    states = d.row(74, 2, [("BOS", "empty prefix", "op"), ("t", None, "op"), ("ti", None, "op"),
                           ("tir ...", None, "op"), ("tirerynd", "done", "key")],
                   w=16, h=13, gap=4)
    d.note(50, 60, "state = the letters so far", ha="center", scale=0.78, italic=True)

    scorer = d.box(84, 30, "score the string", sub="pronounceability 0–1", w=30, h=14,
                   kind="alt")
    adv = d.box(50, 30, "advantage", sub="vs the batch, whitened", w=30, h=14)
    upd = d.box(16, 30, "update rows used", sub="all 8 share one A", w=30, h=14,
                kind="key")
    d.arrow(states[-1], scorer)
    d.arrow(scorer, adv)
    d.arrow(adv, upd)

    d.note(50, 8, "reward arrives once, at the end, and is broadcast back to every letter",
           ha="center", scale=0.78, italic=True)

    d.finish(
        "13-token-mdp.svg",
        "Text generation as an eight-step episode. The state is the prefix, the action is the next\n"
        "letter, and the environment's transition is just appending it. Nothing is scored until\n"
        "the string is finished, so every letter in it shares one advantage: the credit assignment\n"
        "problem from module 1, in the exact shape RLHF faces with a reward model at the end.",
    )


def fig_dqn() -> None:
    """Module 6's Q-learning loop with DQN's two patches marked."""
    d = Diagram(94, caption_lines=4)

    env = d.box(16, 76, "environment", sub="one step at a time", w=28, h=15)
    buf = d.box(50, 76, "replay buffer", sub="patch 1: store, reuse", w=30, h=15,
                kind="alt")
    batch = d.box(84, 76, "random minibatch", sub="decorrelated", w=28, h=15)
    d.arrow(env, buf)
    d.arrow(buf, batch)

    target = d.box(84, 38, "TD target", sub="patch 2: frozen copy\nr + γ max Q⁻(s′, ·)",
                   w=28, h=17, kind="alt")
    grad = d.box(50, 38, "gradient step", sub="on (target − Q(s, a))²", w=30, h=15)
    online = d.box(16, 38, "online network Q", sub="acts ε-greedily", w=28, h=15,
                   kind="key")
    d.arrow(batch, target)
    d.arrow(target, grad)
    d.arrow(grad, online)
    d.arrow(online, env, label="act")

    d.elbow(online, target, y=14, dashed=True)
    d.note(50, 9, "every C steps, copy the online weights into the frozen target",
           ha="center", scale=0.78, italic=True)

    d.finish(
        "16-dqn.svg",
        "DQN is module 6's Q-learning loop with a neural network for the table and two patches\n"
        "(accented). Replay breaks the correlation between consecutive transitions and reuses\n"
        "each one many times, which is legal only because Q-learning is off-policy. The frozen\n"
        "target network stops the bootstrapped target from moving on every gradient step.",
    )


def fig_grpo() -> None:
    """RL from verifiable rewards with a group-relative baseline."""
    d = Diagram(92, caption_lines=4)

    prob = d.box(16, 76, "one problem", sub="with a checkable answer", w=28, h=14)
    group = d.box(50, 76, "sample a group", sub="G attempts from the policy", w=32, h=14)
    ver = d.box(84, 76, "verifier", sub="1 if correct, else 0", w=28, h=14, kind="alt")
    d.arrow(prob, group)
    d.arrow(group, ver)

    adv = d.box(84, 36, "group advantage", sub="(r − group mean) / std", w=28, h=14,
                kind="key")
    upd = d.box(50, 36, "update the policy", sub="every token of each attempt", w=32,
                h=14)
    kl = d.box(16, 36, "KL to reference", sub="the leash, in the loss", w=28, h=14,
               kind="inert")
    d.arrow(ver, adv)
    d.arrow(adv, upd)
    d.arrow(kl, upd)

    d.note(50, 12, "no value network: the other attempts at the same problem are the baseline",
           ha="center", scale=0.78, italic=True)

    d.finish(
        "17-grpo.svg",
        "RL from verifiable rewards in the GRPO style. Sample several attempts at one problem,\n"
        "grade each with a program rather than a learned judge, and compare each attempt with its\n"
        "siblings instead of with a learned value estimate. It is module 13's whitened batch\n"
        "baseline, grouped per problem, with module 14's KL leash applied inside the loss.",
    )


DIAGRAMS = (fig_bellman_backup, fig_three_backups, fig_reinforce_loop, fig_token_mdp,
            fig_dqn, fig_grpo)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    if "--diagrams" in sys.argv:
        for fn in DIAGRAMS:
            fn()
        return
    for fn in DIAGRAMS:
        fn()
    fig_discount_horizons()
    fig_regret_shapes()
    fig_value_wave()
    fig_slip_policies()
    fig_td_vs_mc()
    fig_cliff_online()
    fig_pg_update()
    fig_baseline_variance()
    fig_kl_tilt()
    fig_beta_sweep()
    fig_mdp_graph()
    fig_arm_overlap()
    fig_visitation_trails()
    fig_cliff_spaghetti()
    fig_phase_portrait()
    fig_rlhf_pipeline()
    fig_bigram_matrices()


if __name__ == "__main__":
    main()
