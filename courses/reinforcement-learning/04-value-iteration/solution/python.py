"""Value iteration on a slippery gridworld with a pit.

You know the full model here — every transition probability and reward — so
no episodes are needed: dynamic programming alone solves the world. Fill in
the three TODO blocks, then Run and watch the Lab tab: value spreads
backward from the goal sweep by sweep, and the greedy arrows lock in long
before the numbers stop moving.

Stdout is graded (telemetry lines are ignored by the grader); stderr is
progress chatter.
"""

import json
import sys

import numpy as np

SEED = 3
GAMMA = 0.97
TOL = 1e-3
MAX_SWEEPS = 150
EVAL_EPISODES = 200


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

    def _terminal(self, cell):
        return cell in self.goals or cell in self.cliff

    def _move(self, r, c, a):
        """Deterministic outcome of taking literal action a from (r, c)."""
        dr, dc = self.ACTIONS[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            nr, nc = r, c
        if (nr, nc) in self.cliff:
            return (nr, nc), self.step_reward + self.cliff_reward, True
        if (nr, nc) in self.goals:
            return (nr, nc), self.step_reward + self.goal_reward, True
        return (nr, nc), self.step_reward, False

    def transitions(self, s, a):
        """Full model: [(prob, next_state, reward, done)] — used by planning."""
        r, c = divmod(s, self.cols)
        if self._terminal((r, c)) or (r, c) in self.walls:
            return [(1.0, s, 0.0, True)]
        outcomes = []
        for aa, p in ((a, 1.0 - self.slip), ((a + 1) % 4, self.slip / 2), ((a + 3) % 4, self.slip / 2)):
            if p <= 0.0:
                continue
            cell, reward, done = self._move(r, c, aa)
            outcomes.append((p, self.index(cell), reward, done))
        return outcomes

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
        rows=7, cols=7,
        start=(6, 0),
        goals=[(0, 6)],
        walls=[(0, 3), (1, 3), (2, 3), (4, 2), (4, 3)],
        cliff=[(2, 5)],
        slip=0.15,
        step_reward=-1.0,
        goal_reward=30.0,
        cliff_reward=-25.0,
        max_steps=100,
    )


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def q_from_v(env, V):
    """One-step lookahead: turn a state-value guess V into action values.

    TODO 1: return a (n_states, 4) array where

        Q[s, a] = sum over env.transitions(s, a) of
                      p * (r + GAMMA * V[s2] * (0 if done else 1))

    The `done` mask matters: value must not leak out of terminal states.
    """
    Q = np.zeros((env.n_states, env.n_actions))
    for s in range(env.n_states):
        for a in range(env.n_actions):
            total = 0.0
            for p, s2, r, done in env.transitions(s, a):
                total += p * (r + (0.0 if done else GAMMA * V[s2]))
            Q[s, a] = total
    return Q


def sweep(env, V):
    """One Bellman-optimality sweep.

    TODO 2: compute Q = q_from_v(env, V), take the max over actions to get
    the new V, and return (new_V, delta) where delta = max |new_V - V|.
    """
    Q = q_from_v(env, V)
    new_V = Q.max(axis=1)
    delta = float(np.abs(new_V - V).max())
    return new_V, delta


def greedy_policy(Q):
    """TODO 3: per-state argmax over the action axis (ties -> lowest index)."""
    return Q.argmax(axis=1)


# ═══════════════════ PLANNING HARNESS (provided — don't edit) ═════════════════


def snapshot(env, V, Q, label):
    viz(t="grid", label=label,
        v=[round(float(v), 2) for v in V],
        pi=[int(a) for a in greedy_policy(Q)])


def record_rollout(env, Q, rng, label):
    pi = greedy_policy(Q)
    s = env.reset()
    frames = [list(divmod(s, env.cols))]
    total = 0.0
    for _ in range(env.max_steps):
        s, r, done = env.step(int(pi[s]), rng)
        frames.append(list(divmod(s, env.cols)))
        total += r
        if done:
            break
    viz(t="rollout", label=label, frames=frames, ret=round(total, 1))
    return total


def main():
    rng = np.random.default_rng(SEED)
    env = make_env()
    viz(t="run", env="gridworld", **env.meta())

    print("=== Value iteration ===")
    print(f"grid: {env.rows}x{env.cols}   gamma: {GAMMA}   slip: {env.slip}   tolerance: {TOL:g}")

    # Unit check for the terminal mask. In this world terminal cells are
    # absorbing with zero reward, so during planning their value stays at 0
    # and a missing mask would never change the answer. That is exactly why
    # it is tested directly: put a value of 100 on the goal cell and back up
    # the cell below it. Moving up enters the goal (+29, done), so only the
    # reward may count: 0.85*29 + 0.075*(-1) + 0.075*(-1) = 24.5. A missing
    # mask adds 0.85*0.97*100 and gives 106.95.
    goal = sorted(env.goals)[0]
    probe = np.zeros(env.n_states)
    probe[env.index(goal)] = 100.0
    below_goal = env.index((goal[0] + 1, goal[1]))
    mask_ok = abs(q_from_v(env, probe)[below_goal, 0] - 24.5) < 1e-9
    print(f"terminal outcomes add no future value (the done mask): {mask_ok}")

    V = np.zeros(env.n_states)
    sweeps = 0
    for k in range(1, MAX_SWEEPS + 1):
        V, delta = sweep(env, V)
        sweeps = k
        Q = q_from_v(env, V)
        viz(t="metric", s="max |ΔV| per sweep", x=k, y=round(delta, 6))
        if k <= 8 or k % 10 == 0:
            snapshot(env, V, Q, f"sweep {k}")
        if k in (1, 3):
            record_rollout(env, Q, rng, f"greedy after sweep {k}")
        if k % 20 == 0:
            log(f"sweep {k}: max |dV| = {delta:.5f}")
        if delta < TOL:
            break

    Q = q_from_v(env, V)
    snapshot(env, V, Q, f"sweep {sweeps} (final)")
    record_rollout(env, Q, rng, "greedy after convergence")
    viz(t="policy", kind="qtable", q=[[round(float(x), 3) for x in row] for row in Q])

    print(f"converged in at most 120 sweeps: {sweeps < 120}")
    start_idx = env.index(env.start)
    print(f"V(start): {V[start_idx]:.3f}")
    print(f"V(start) in a sane band (2 to 10): {2.0 < V[start_idx] < 10.0}")

    # The greedy policy must actually work when executed in the slippery world.
    pi = greedy_policy(Q)
    successes = 0
    returns = []
    for _ in range(EVAL_EPISODES):
        s = env.reset()
        total = 0.0
        for _ in range(env.max_steps):
            s, r, done = env.step(int(pi[s]), rng)
            total += r
            if done:
                break
        returns.append(total)
        if divmod(s, env.cols) in [tuple(g) for g in env.goals]:
            successes += 1
    success_rate = successes / EVAL_EPISODES
    avg_return = float(np.mean(returns))
    log(f"eval: success rate {success_rate:.2f}, avg return {avg_return:.2f}")
    viz(t="note", text=f"eval: {successes}/{EVAL_EPISODES} slippery episodes reached the goal ({success_rate:.1%})")

    print(f"greedy policy reaches the goal in at least 80% of episodes: {success_rate >= 0.8}")
    print(f"average evaluation return above 0: {avg_return > 0.0}")

    print()
    all_ok = (
        mask_ok
        and sweeps < 120
        and 2.0 < V[start_idx] < 10.0
        and success_rate >= 0.8
        and avg_return > 0.0
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
