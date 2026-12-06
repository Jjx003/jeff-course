"""Tabular Q-learning in a slippery maze.

No model this time: the agent only sees (state, action, reward, next state)
tuples from its own experience. Fill in the three TODO blocks, then Run and
keep the Lab tab open — the board starts as a flat unknown, value bleeds
backward from the goal as episodes accumulate, the greedy arrows organize
into a route, and the recorded episodes replay the flailing early agent next
to the trained one.

Stdout is graded (telemetry ignored); stderr is progress chatter.
"""

import json
import sys

import numpy as np

SEED = 11
GAMMA = 0.95
ALPHA = 0.2
EPISODES = 500
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_UNTIL = 300  # episode at which epsilon reaches EPS_END
EVAL_EPISODES = 200
SNAP_EVERY = 25
ROLLOUT_AT = (1, 50, 150, 500)


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ══════════════════ ENVIRONMENT (provided — skim, don't edit) ═════════════════


class GridWorld:
    """Cells are (row, col); state index = row * cols + col.

    Actions: 0=up, 1=right, 2=down, 3=left. With probability `slip` the
    action is replaced by one of its two perpendicular neighbours (50/50).
    Moving off-grid or into a wall leaves you in place. Entering a pit
    (cliff) or a goal ends the episode with its reward; every step also
    costs `step_reward`.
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
    return GridWorld(
        rows=6, cols=8,
        start=(5, 0),
        goals=[(5, 7)],
        walls=[
            (0, 3), (1, 3), (3, 3), (4, 3), (5, 3),
            (1, 1), (2, 1), (3, 1),
            (1, 5), (1, 6), (2, 6), (3, 6),
            (3, 2),
        ],
        cliff=[(3, 4)],
        slip=0.1,
        step_reward=-1.0,
        goal_reward=30.0,
        cliff_reward=-25.0,
        max_steps=150,
    )


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def epsilon_schedule(episode):
    """Linear decay: EPS_START at episode 1 down to EPS_END at episode
    EPS_DECAY_UNTIL, then flat at EPS_END.

    TODO 1: interpolate linearly on (episode - 1) / (EPS_DECAY_UNTIL - 1)
    and clamp. Early episodes must explore hard; late episodes must mostly
    trust the table.
    """
    frac = min(1.0, (episode - 1) / (EPS_DECAY_UNTIL - 1))
    return EPS_START + frac * (EPS_END - EPS_START)


def epsilon_greedy_action(Q, s, epsilon, rng):
    """With probability epsilon a uniformly random action, otherwise the
    greedy one.

    TODO 2: rng.random() for the coin, rng.integers(4) for the random
    action, np.argmax for the greedy one.
    """
    if rng.random() < epsilon:
        return int(rng.integers(4))
    return int(np.argmax(Q[s]))


def q_learning_update(Q, s, a, r, s2, done, alpha):
    """The Q-learning (off-policy TD) update, in place.

    TODO 3:
        target = r                        if done
                 r + GAMMA * max Q[s2]    otherwise
        Q[s, a] += alpha * (target - Q[s, a])

    The max over next actions — not the action actually taken next — is
    what makes this OFF-policy: the table learns about the greedy policy
    while behaviour stays epsilon-soft.
    """
    target = r if done else r + GAMMA * float(np.max(Q[s2]))
    Q[s, a] += alpha * (target - Q[s, a])


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def snapshot(env, Q, label):
    viz(t="grid", label=label,
        q=[[round(float(x), 2) for x in row] for row in Q])


def greedy_episode(env, Q, rng):
    """Run one greedy episode; returns (frames, total_reward, reached_goal)."""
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
    return frames, total, reached


def main():
    rng = np.random.default_rng(SEED)
    env = make_env()
    viz(t="run", env="gridworld", **env.meta())

    print("=== Tabular Q-learning ===")
    print(f"grid: {env.rows}x{env.cols}   episodes: {EPISODES}   alpha: {ALPHA}   gamma: {GAMMA}   slip: {env.slip}")

    # Unit check first: one update on a toy table, exact arithmetic.
    toy = np.zeros((2, 4))
    toy[1] = [1.0, 2.0, 3.0, 4.0]
    q_learning_update(toy, 0, 2, 5.0, 1, False, 0.5)
    expected = 0.5 * (5.0 + GAMMA * 4.0)
    print(f"single update matches the Bellman target: {abs(toy[0, 2] - expected) < 1e-12}")
    q_learning_update(toy, 0, 0, -3.0, 1, True, 1.0)
    print(f"terminal update ignores the next state: {abs(toy[0, 0] - (-3.0)) < 1e-12}")

    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for ep in range(1, EPISODES + 1):
        eps = epsilon_schedule(ep)
        s = env.reset()
        total = 0.0
        for _ in range(env.max_steps):
            a = epsilon_greedy_action(Q, s, eps, rng)
            s2, r, done = env.step(a, rng)
            q_learning_update(Q, s, a, r, s2, done, ALPHA)
            total += r
            s = s2
            if done:
                break
        returns.append(total)
        viz(t="metric", s="return per episode", x=ep, y=round(total, 1))
        viz(t="metric", s="epsilon", x=ep, y=round(eps, 3))
        if ep % SNAP_EVERY == 0 or ep == 1:
            snapshot(env, Q, f"episode {ep}")
        if ep in ROLLOUT_AT:
            frames, total_r, _ = greedy_episode(env, Q, rng)
            viz(t="rollout", label=f"greedy after episode {ep}", frames=frames, ret=round(total_r, 1))
        if ep % 100 == 0:
            log(f"episode {ep}/{EPISODES}: eps {eps:.2f}, return {total:.0f}")

    viz(t="policy", kind="qtable", q=[[round(float(x), 6) for x in row] for row in Q])

    early = float(np.mean(returns[:50]))
    late = float(np.mean(returns[-50:]))
    log(f"training: first-50 mean return {early:.1f}, last-50 mean return {late:.1f}")
    print(f"later episodes beat early ones by 20+: {late > early + 20.0}")

    successes = 0
    eval_returns = []
    for _ in range(EVAL_EPISODES):
        _, total, reached = greedy_episode(env, Q, rng)
        eval_returns.append(total)
        successes += int(reached)
    success_rate = successes / EVAL_EPISODES
    avg_return = float(np.mean(eval_returns))
    log(f"eval: success rate {success_rate:.2f}, avg return {avg_return:.2f}")
    viz(t="note", text=f"eval: {successes}/{EVAL_EPISODES} greedy episodes reached the goal ({success_rate:.1%})")

    print(f"greedy policy reaches the goal in at least 85% of episodes: {success_rate >= 0.85}")
    print(f"average evaluation return above 0: {avg_return > 0.0}")

    print()
    all_ok = (
        abs(toy[0, 2] - expected) < 1e-12
        and abs(toy[0, 0] - (-3.0)) < 1e-12
        and late > early + 20.0
        and success_rate >= 0.85
        and avg_return > 0.0
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
