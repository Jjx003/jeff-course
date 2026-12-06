"""REINFORCE on CartPole with a linear softmax policy.

No value table this time — the policy itself is the learned object: a 2x4
weight matrix mapping [x, x_dot, theta, theta_dot] to action logits.
REINFORCE nudges the weights toward whatever the episode's own returns say
worked. Fill in the three TODO blocks, then Run and watch the Lab tab: the
recorded episodes go from instant faceplants to a pole that refuses to
fall, and when training finishes the trained policy runs live in your
browser — nudge it.

Stdout is graded (telemetry ignored); stderr is progress chatter.
"""

import json
import sys

import numpy as np

SEED = 4
GAMMA = 0.99
LR = 0.1
BATCH = 8
MAX_ITERS = 150
TARGET_RETURN = 475.0  # early-stop when the batch mean reaches this
EVAL_EPISODES = 20
ROLLOUT_AT = (1, 10, 40)


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ══════════════════ ENVIRONMENT (provided — skim, don't edit) ═════════════════


class CartPole:
    """The classic cart-pole balancing task (Euler integration).

    Observation: [x, x_dot, theta, theta_dot]. Actions: 0 pushes the cart
    left, 1 pushes right. Reward is +1 per step. The episode ends when the
    cart leaves +/-2.4 m, the pole passes +/-12 degrees, or 500 steps pass.
    """

    GRAVITY = 9.8
    MASS_CART = 1.0
    MASS_POLE = 0.1
    LENGTH = 0.5  # half the pole
    FORCE_MAG = 10.0
    TAU = 0.02
    X_LIMIT = 2.4
    THETA_LIMIT = 12 * np.pi / 180
    MAX_STEPS = 500

    def reset(self, rng):
        self.state = rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.FORCE_MAG if action == 1 else -self.FORCE_MAG
        total_mass = self.MASS_CART + self.MASS_POLE
        pml = self.MASS_POLE * self.LENGTH
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        temp = (force + pml * theta_dot**2 * sin_t) / total_mass
        theta_acc = (self.GRAVITY * sin_t - cos_t * temp) / (
            self.LENGTH * (4.0 / 3.0 - self.MASS_POLE * cos_t**2 / total_mass)
        )
        x_acc = temp - pml * theta_acc * cos_t / total_mass

        self.state = np.array([
            x + self.TAU * x_dot,
            x_dot + self.TAU * x_acc,
            theta + self.TAU * theta_dot,
            theta_dot + self.TAU * theta_acc,
        ])
        self.t += 1
        fell = abs(self.state[0]) > self.X_LIMIT or abs(self.state[2]) > self.THETA_LIMIT
        done = fell or self.t >= self.MAX_STEPS
        return self.state.copy(), 1.0, done

    def meta(self):
        return dict(
            gravity=self.GRAVITY, massCart=self.MASS_CART, massPole=self.MASS_POLE,
            length=self.LENGTH, forceMag=self.FORCE_MAG, tau=self.TAU,
            xThreshold=self.X_LIMIT, thetaThreshold=self.THETA_LIMIT,
            maxSteps=self.MAX_STEPS,
        )


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def policy_probs(W, obs):
    """Action probabilities of the linear softmax policy.

    TODO 1: logits = W @ obs (a 2-vector). Return softmax(logits), computed
    stably: subtract the max logit before exponentiating.
    """
    logits = W @ obs
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def returns_to_go(rewards):
    """Discounted return from every timestep to the end of its episode.

    TODO 2: walk the reward list BACKWARD accumulating

        G_t = r_t + GAMMA * G_{t+1}

    and return the array [G_0, G_1, ..., G_T]. The action at step t is
    credited only with what came after it — rewards it could still affect.
    """
    G = np.zeros(len(rewards))
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + GAMMA * running
        G[t] = running
    return G


def policy_gradient(W, episodes):
    """REINFORCE gradient over a batch of episodes, with a whitened baseline.

    Each episode is a list of (obs, action, reward). TODO 3:

      1. Compute returns_to_go for every episode; concatenate them all into
         one long vector and whiten it: adv = (G - mean) / (std + 1e-8).
         The mean acts as the baseline; the std stops the step size from
         breathing with episode length.
      2. For every step, with p = policy_probs(W, obs):

             grad_logits = onehot(action) - p          # d log pi / d logits
             grad += np.outer(grad_logits, obs) * adv_for_that_step

      3. Return grad / len(episodes).
    """
    all_G = np.concatenate([returns_to_go([r for _, _, r in ep]) for ep in episodes])
    adv = (all_G - all_G.mean()) / (all_G.std() + 1e-8)

    grad = np.zeros_like(W)
    i = 0
    for ep in episodes:
        for obs, action, _ in ep:
            p = policy_probs(W, obs)
            grad_logits = -p
            grad_logits[action] += 1.0
            grad += np.outer(grad_logits, obs) * adv[i]
            i += 1
    return grad / len(episodes)


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def run_episode(env, W, rng, greedy=False, record=False):
    obs = env.reset(rng)
    steps = []
    frames = []
    total = 0.0
    done = False
    while not done:
        p = policy_probs(W, obs)
        action = int(np.argmax(p)) if greedy else int(rng.random() < p[1])
        if record:
            frames.append([round(float(obs[0]), 3), round(float(obs[2]), 4)])
        next_obs, r, done = env.step(action)
        steps.append((obs, action, r))
        total += r
        obs = next_obs
    return steps, total, frames


def main():
    rng = np.random.default_rng(SEED)
    env = CartPole()
    viz(t="run", env="cartpole", **env.meta())

    print("=== REINFORCE on CartPole ===")
    print(f"policy: linear softmax (2x4)   batch: {BATCH} episodes   lr: {LR}   gamma: {GAMMA}")

    # Unit check: returns-to-go on a tiny reward list, exact arithmetic.
    G = returns_to_go([1.0, 1.0, 1.0])
    expected_G0 = 1.0 + GAMMA * (1.0 + GAMMA)
    print(f"returns-to-go discounts correctly: {abs(G[0] - expected_G0) < 1e-12 and abs(G[2] - 1.0) < 1e-12}")
    p = policy_probs(np.zeros((2, 4)), np.ones(4))
    print(f"zero weights give a 50/50 policy: {abs(p[0] - 0.5) < 1e-12}")

    W = np.zeros((2, 4))
    iters_used = MAX_ITERS
    solved = False
    for it in range(1, MAX_ITERS + 1):
        episodes = []
        batch_returns = []
        for _ in range(BATCH):
            steps, total, _ = run_episode(env, W, rng)
            episodes.append(steps)
            batch_returns.append(total)
        W += LR * policy_gradient(W, episodes)

        mean_ret = float(np.mean(batch_returns))
        viz(t="metric", s="batch mean return", x=it, y=round(mean_ret, 1))
        if it in ROLLOUT_AT:
            _, total, frames = run_episode(env, W, rng, greedy=True, record=True)
            viz(t="rollout", label=f"greedy after iteration {it}", frames=frames[:500], ret=int(total))
        if it % 10 == 0:
            log(f"iteration {it}/{MAX_ITERS}: batch mean return {mean_ret:.0f}")
        if mean_ret >= TARGET_RETURN:
            iters_used = it
            solved = True
            break

    _, total, frames = run_episode(env, W, rng, greedy=True, record=True)
    viz(t="rollout", label="greedy after training", frames=frames[:500], ret=int(total))
    viz(t="policy", kind="linear-softmax", w=[[round(float(x), 4) for x in row] for row in W])

    eval_returns = []
    for _ in range(EVAL_EPISODES):
        _, total, _ = run_episode(env, W, rng, greedy=True)
        eval_returns.append(total)
    avg_eval = float(np.mean(eval_returns))
    log(f"stopped after {iters_used} iterations; greedy eval mean {avg_eval:.0f}")
    viz(t="note", text=f"greedy policy balances for {avg_eval:.0f} steps on average")

    print(f"training reached a {TARGET_RETURN:.0f} batch mean within {MAX_ITERS} iterations: {solved}")
    print(f"greedy policy balances 400+ steps on average: {avg_eval >= 400.0}")

    print()
    all_ok = (
        abs(G[0] - expected_G0) < 1e-12
        and abs(p[0] - 0.5) < 1e-12
        and solved
        and avg_eval >= 400.0
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
