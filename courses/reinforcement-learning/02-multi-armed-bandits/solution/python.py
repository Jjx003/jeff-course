"""Ten-armed Gaussian bandit: epsilon-greedy vs UCB.

Everything graded goes to stdout with a fixed seed. Training telemetry goes
to stdout as `@viz` lines (the Lab tab renders them; the grader ignores
them). Per-step chatter goes to stderr.

Fill in the three TODO blocks, then Run and watch the Lab tab: the bars are
your value estimates converging onto the hidden true means while the pull
counts pile up on the best arm.
"""

import json
import sys

import numpy as np

SEED = 7
ARMS = 10
STEPS = 2000
EPSILON = 0.1
UCB_C = 2.0
SNAP_EVERY = 25


def viz(**event):
    """One telemetry line for the Lab tab."""
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    """Progress chatter -> stderr, so it never touches grading."""
    print(msg, file=sys.stderr, flush=True)


# ══════════════════ ENVIRONMENT (provided — skim, don't edit) ═════════════════


class Bandit:
    """Each arm pays N(mean_k, 1). The agent never sees the means."""

    def __init__(self, rng):
        self.means = rng.normal(0.0, 1.0, size=ARMS)

    def pull(self, arm, rng):
        return float(rng.normal(self.means[arm], 1.0))


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def update_estimate(estimates, counts, arm, reward):
    """Record one pull: bump counts[arm], then move estimates[arm] toward
    the reward by the incremental-mean rule.

    TODO 1:
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]

    After n calls for one arm, estimates[arm] must equal the plain average
    of that arm's n rewards — no reward list kept anywhere.
    """
    counts[arm] += 1
    estimates[arm] += (reward - estimates[arm]) / counts[arm]


def select_epsilon_greedy(estimates, counts, t, rng):
    """With probability EPSILON pick a uniformly random arm (explore);
    otherwise pick the arm with the highest current estimate (exploit).

    TODO 2: use rng.random() for the coin flip and rng.integers(ARMS) for
    the random arm. Break exploit ties however np.argmax does (lowest index).
    """
    if rng.random() < EPSILON:
        return int(rng.integers(ARMS))
    return int(np.argmax(estimates))


def select_ucb(estimates, counts, t, rng):
    """Upper-Confidence-Bound selection.

    TODO 3: any arm never pulled goes first (lowest untried index). Otherwise
    pick argmax of

        estimates[a] + UCB_C * sqrt(ln(t) / counts[a])

    The bonus is large for rarely-pulled arms and shrinks as an arm gets
    pulled — optimism that pays for its own exploration.
    """
    untried = np.flatnonzero(counts == 0)
    if untried.size:
        return int(untried[0])
    bonus = UCB_C * np.sqrt(np.log(t) / counts)
    return int(np.argmax(estimates + bonus))


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def run_agent(name, bandit, select, rng):
    estimates = np.zeros(ARMS)
    counts = np.zeros(ARMS, dtype=np.int64)
    best_mean = float(bandit.means.max())
    best_arm = int(np.argmax(bandit.means))
    total = 0.0
    regret = 0.0
    viz(t="note", text=f"phase: {name}")
    for t in range(1, STEPS + 1):
        arm = select(estimates, counts, t, rng)
        reward = bandit.pull(arm, rng)
        update_estimate(estimates, counts, arm, reward)
        total += reward
        regret += best_mean - float(bandit.means[arm])
        if t % SNAP_EVERY == 0 or t == STEPS:
            viz(t="metric", s=f"avg reward ({name})", x=t, y=round(total / t, 4))
            viz(t="metric", s=f"cumulative regret ({name})", x=t, y=round(regret, 3))
            viz(t="bandit", pulls=counts.tolist(), est=[round(float(e), 3) for e in estimates], step=t)
        if t % 500 == 0:
            # Windows consoles mangle the ε in stderr; keep the log ASCII.
            log(f"{name.replace('ε', 'epsilon')}: step {t}/{STEPS}, avg reward {total / t:.3f}")
    return {
        "estimates": estimates,
        "counts": counts,
        "avg_reward": total / STEPS,
        "regret": regret,
        "best_share": float(counts[best_arm]) / STEPS,
    }


def main():
    rng = np.random.default_rng(SEED)
    bandit = Bandit(rng)
    viz(t="run", env="bandit", arms=ARMS, means=[round(float(m), 3) for m in bandit.means])

    print("=== Ten-armed Gaussian bandit ===")
    print(f"arms: {ARMS}   steps per agent: {STEPS}   epsilon: {EPSILON}   ucb c: {UCB_C}")

    # Unit check: the incremental mean must equal the batch mean, exactly.
    est = np.zeros(1)
    cnt = np.zeros(1, dtype=np.int64)
    for r in (1.0, 2.0, 6.0):
        update_estimate(est, cnt, 0, r)
    print(f"incremental mean equals the sample mean: {abs(est[0] - 3.0) < 1e-12}")

    print()
    print("--- epsilon-greedy ---")
    eg = run_agent("ε-greedy", bandit, select_epsilon_greedy, rng)
    gap_eg = float(bandit.means.max()) - eg["avg_reward"]
    print(f"pulled the best arm most often: {bool(eg['counts'].argmax() == bandit.means.argmax())}")
    print(f"best-arm share above 0.65: {eg['best_share'] > 0.65}")
    print(f"avg reward within 0.35 of the best arm: {gap_eg < 0.35}")

    print()
    print("--- UCB ---")
    ucb = run_agent("UCB", bandit, select_ucb, rng)
    gap_ucb = float(bandit.means.max()) - ucb["avg_reward"]
    print(f"tried every arm at least once: {bool((ucb['counts'] > 0).all())}")
    print(f"avg reward within 0.25 of the best arm: {gap_ucb < 0.25}")
    print(f"less regret than epsilon-greedy: {ucb['regret'] < eg['regret']}")

    log(f"epsilon-greedy: regret {eg['regret']:.1f}, best-arm share {eg['best_share']:.2f}")
    log(f"ucb:            regret {ucb['regret']:.1f}, best-arm share {ucb['best_share']:.2f}")

    print()
    all_ok = (
        abs(est[0] - 3.0) < 1e-12
        and eg["counts"].argmax() == bandit.means.argmax()
        and eg["best_share"] > 0.65
        and gap_eg < 0.35
        and (ucb["counts"] > 0).all()
        and gap_ucb < 0.25
        and ucb["regret"] < eg["regret"]
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
