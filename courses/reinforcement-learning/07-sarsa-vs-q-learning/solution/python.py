"""SARSA vs Q-learning on the cliff walk.

The classic experiment from Sutton & Barto 6.6. Both agents learn the same
world with the same epsilon-greedy behaviour; the only difference is one
line — whose action shows up in the TD target. That one line splits them
into a daredevil and a safety engineer, and you can watch it happen: the
Lab tab shows both value maps, both online learning curves, and both final
routes along (or well away from) the cliff edge.

You implement the SARSA update; Q-learning ships pre-built for comparison.
Stdout is graded (telemetry ignored); stderr is progress chatter.
"""

import json
import sys

import numpy as np

SEED = 5
GAMMA = 1.0
ALPHA = 0.5
EPSILON = 0.1  # fixed — no decay, that's the point of the experiment
EPISODES = 800
SNAP_EVERY = 50


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ══════════════════ ENVIRONMENT (provided — skim, don't edit) ═════════════════


class GridWorld:
    """Cells are (row, col); state index = row * cols + col.

    Actions: 0=up, 1=right, 2=down, 3=left. Moving off-grid or into a wall
    leaves you in place. Entering a cliff cell or a goal ends the episode
    with its reward; every step also costs `step_reward`.
    """

    ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))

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
        self.n_actions = 4

    def index(self, cell):
        return cell[0] * self.cols + cell[1]

    def _move(self, r, c, a):
        dr, dc = self.ACTIONS[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            nr, nc = r, c
        if (nr, nc) in self.cliff:
            return (nr, nc), self.step_reward + self.cliff_reward, True
        if (nr, nc) in self.goals:
            return (nr, nc), self.step_reward + self.goal_reward, True
        return (nr, nc), self.step_reward, False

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

    def meta(self):
        return dict(
            rows=self.rows, cols=self.cols, start=list(self.start),
            goals=[list(g) for g in sorted(self.goals)],
            walls=[list(w) for w in sorted(self.walls)],
            cliff=[list(x) for x in sorted(self.cliff)],
            slip=self.slip, stepReward=self.step_reward,
            goalReward=self.goal_reward, cliffReward=self.cliff_reward,
            maxSteps=self.max_steps,
        )


def make_env():
    """The Sutton & Barto cliff: bottom row between start and goal is lava."""
    return GridWorld(
        rows=4, cols=12,
        start=(3, 0),
        goals=[(3, 11)],
        cliff=[(3, c) for c in range(1, 11)],
        slip=0.0,
        step_reward=-1.0,
        goal_reward=0.0,
        cliff_reward=-100.0,
        max_steps=200,
    )


# ═══════════════════ PROVIDED AGENT PIECES (don't edit) ═══════════════════════


def epsilon_greedy_action(Q, s, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(4))
    return int(np.argmax(Q[s]))


def q_learning_update(Q, s, a, r, s2, done, alpha):
    """Off-policy: the target uses the BEST next action, whoever takes it."""
    target = r if done else r + GAMMA * float(np.max(Q[s2]))
    Q[s, a] += alpha * (target - Q[s, a])


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def sarsa_update(Q, s, a, r, s2, a2, done, alpha):
    """The SARSA (on-policy TD) update, in place.

    TODO:
        target = r                     if done
                 r + GAMMA * Q[s2, a2] otherwise
        Q[s, a] += alpha * (target - Q[s, a])

    a2 is the action the epsilon-greedy behaviour policy ACTUALLY takes
    next. That single substitution — Q[s2, a2] instead of max Q[s2] — makes
    the agent value states by what it will really do there, exploration
    fumbles included. Near a cliff, that matters.
    """
    target = r if done else r + GAMMA * float(Q[s2, a2])
    Q[s, a] += alpha * (target - Q[s, a])


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def train_q_learning(env, rng):
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for ep in range(1, EPISODES + 1):
        s = env.reset()
        total = 0.0
        for _ in range(env.max_steps):
            a = epsilon_greedy_action(Q, s, EPSILON, rng)
            s2, r, done = env.step(a, rng)
            q_learning_update(Q, s, a, r, s2, done, ALPHA)
            total += r
            s = s2
            if done:
                break
        returns.append(total)
        viz(t="metric", s="online return (Q-learning)", x=ep, y=round(total, 1))
        if ep % SNAP_EVERY == 0:
            viz(t="grid", label=f"Q-learning · episode {ep}",
                q=[[round(float(x), 1) for x in row] for row in Q])
    return Q, returns


def train_sarsa(env, rng):
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for ep in range(1, EPISODES + 1):
        s = env.reset()
        a = epsilon_greedy_action(Q, s, EPSILON, rng)
        total = 0.0
        for _ in range(env.max_steps):
            s2, r, done = env.step(a, rng)
            a2 = epsilon_greedy_action(Q, s2, EPSILON, rng)
            sarsa_update(Q, s, a, r, s2, a2, done, ALPHA)
            total += r
            s, a = s2, a2
            if done:
                break
        returns.append(total)
        viz(t="metric", s="online return (SARSA)", x=ep, y=round(total, 1))
        if ep % SNAP_EVERY == 0:
            viz(t="grid", label=f"SARSA · episode {ep}",
                q=[[round(float(x), 1) for x in row] for row in Q])
    return Q, returns


def greedy_rollout(env, Q, rng, label):
    s = env.reset()
    frames = [list(divmod(s, env.cols))]
    total = 0.0
    for _ in range(env.max_steps):
        a = int(np.argmax(Q[s]))
        s, r, done = env.step(a, rng)
        frames.append(list(divmod(s, env.cols)))
        total += r
        if done:
            break
    reached = divmod(s, env.cols) in [tuple(g) for g in env.goals]
    viz(t="rollout", label=label, frames=frames, ret=round(total, 1))
    return total, reached, len(frames) - 1


def main():
    env = make_env()
    viz(t="run", env="gridworld", **env.meta())

    print("=== SARSA vs Q-learning: the cliff walk ===")
    print(f"grid: {env.rows}x{env.cols}   episodes: {EPISODES} each   alpha: {ALPHA}   epsilon: {EPSILON} (fixed)")

    # Unit check: one SARSA update, exact arithmetic.
    toy = np.zeros((2, 4))
    toy[1] = [1.0, 2.0, 3.0, 4.0]
    sarsa_update(toy, 0, 1, 2.0, 1, 0, False, 0.5)   # a2=0 -> uses Q[1,0]=1, NOT max=4
    print(f"target uses the taken action, not the max: {abs(toy[0, 1] - 0.5 * (2.0 + GAMMA * 1.0)) < 1e-12}")
    sarsa_update(toy, 0, 3, -2.0, 1, 3, True, 1.0)
    print(f"terminal update ignores the next state: {abs(toy[0, 3] - (-2.0)) < 1e-12}")

    print()
    log("training Q-learning...")
    viz(t="note", text="training Q-learning...")
    Qq, ret_q = train_q_learning(env, np.random.default_rng(SEED))
    log("training SARSA...")
    viz(t="note", text="training SARSA...")
    Qs, ret_s = train_sarsa(env, np.random.default_rng(SEED + 1))

    rollout_rng = np.random.default_rng(SEED + 2)
    q_total, q_reached, q_len = greedy_rollout(env, Qq, rollout_rng, "Q-learning · greedy route")
    s_total, s_reached, s_len = greedy_rollout(env, Qs, rollout_rng, "SARSA · greedy route")
    viz(t="policy", kind="qtable", q=[[round(float(x), 3) for x in row] for row in Qq])
    viz(t="note", text=f"routes: Q-learning {q_len} steps along the edge, SARSA {s_len} steps around")

    online_q = float(np.mean(ret_q[-100:]))
    online_s = float(np.mean(ret_s[-100:]))
    log(f"greedy routes: Q-learning {q_len} steps ({q_total:.0f}), SARSA {s_len} steps ({s_total:.0f})")
    log(f"online return, last 100 episodes: Q-learning {online_q:.1f}, SARSA {online_s:.1f}")

    print(f"both greedy routes reach the goal: {q_reached and s_reached}")
    print(f"Q-learning found the optimal 13-step edge route: {q_len == 13}")
    print(f"SARSA's greedy route detours away from the edge: {s_len > 13}")
    print(f"SARSA earns more while learning (last 100 online returns): {online_s > online_q}")

    print()
    all_ok = (
        abs(toy[0, 1] - 0.5 * (2.0 + GAMMA * 1.0)) < 1e-12
        and abs(toy[0, 3] - (-2.0)) < 1e-12
        and q_reached and s_reached
        and q_len == 13
        and s_len > 13
        and online_s > online_q
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
