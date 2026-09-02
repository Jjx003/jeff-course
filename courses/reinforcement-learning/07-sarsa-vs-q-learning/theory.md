# Deeper: On-Policy vs Off-Policy

## Where SARSA comes from — the other Bellman equation

Module 6 derived Q-learning by sampling the Bellman *optimality* equation. Module 4 stated that there are two Bellman equations. That is not a coincidence; it is the whole module.

> **Derivation (two equations, two algorithms):** Write both Bellman equations at the level of $Q$, for the policy $\pi$ actually behaving:
>
> $$
> \text{expectation:}\quad Q^\pi(s,a) = \mathbb{E}\bigl[r + \gamma\, Q^\pi(s', a')\bigr], \quad a' \sim \pi(\cdot \mid s')
> $$
> $$
> \text{optimality:}\quad Q^*(s,a) = \mathbb{E}\bigl[r + \gamma \max_{a'} Q^*(s', a')\bigr]
> $$
>
> Now do to each what module 6 did: replace the expectation with one lived transition and average incrementally. Sampling the optimality equation needs $(s, a, r, s')$ — the max supplies its own action — and yields Q-learning. Sampling the expectation equation needs one more thing: an actual draw $a' \sim \pi$, because the equation averages over what the policy *really does next*. That extra requirement is why the quintuple $(s,a,r,s',a')$ appears, why the harness must choose $a'$ before updating, and why the algorithm is named by its data signature. There was never a design choice in either algorithm — each is the unique sampled version of its equation.

> **Key idea:** SARSA and Q-learning are not two tricks; they are the course's two Bellman equations, each paid for in samples. Everything downstream — the safe route vs the edge route, replay legality, PPO's freshness requirement — is a consequence of *which equation* a method samples, which is always the first thing to identify in any TD algorithm you meet.

## Two questions, two algorithms

Every TD control method answers: *toward what policy's value am I updating?*

- **SARSA (on-policy)** evaluates the policy generating the data — epsilon-greedy, fumbles included. It converges toward $Q^{\pi_\varepsilon}$: the value of the actual, imperfect behaviour. Greedy-with-respect-to-that is the best policy *for an agent that will keep fumbling*.
- **Q-learning (off-policy)** evaluates the greedy policy regardless of behaviour. It converges toward $Q^*$: the value of a hypothetical flawless executor.

Neither is "more correct." They answer different questions, and the cliff is engineered so the answers separate on screen.

## The expected-value accounting

Take the cell one step above the middle of the cliff, and the action "move right" (along the edge). Under epsilon-greedy with $\varepsilon = 0.1$, roughly 1 in 40 moves from an edge cell ends in the cliff (epsilon 0.1, one of four random actions is "down"). Cost per edge step ≈ $0.025 \times 100 = 2.5$ extra — versus a detour that costs 2 extra steps *total*. SARSA's target samples those fumbles, so the edge row's values absorb the 2.5-per-step tax and the argmax flips to the safe row. Q-learning's max never samples the fumble — "down" simply loses the max — so the edge stays priced as if perfection were available.

This is why the answer to the problem page's prediction question is: **SARSA's route changes** (with $\varepsilon = 0.01$ the fumble tax drops 10×, the edge becomes worth it, and SARSA's greedy route slides down toward the edge). Q-learning's route was already optimal and stays put. As $\varepsilon \to 0$ the two algorithms literally become the same algorithm.

![Two panels of the cliff grid, each with sixty late-training episode trajectories drawn as translucent jittered trails. Q-learning's red bundle runs tight along the row just above the cliff with red x marks scattered where episodes fell in — 14 of 60. SARSA's blue bundle arcs through the top rows and shows a single fall.](/courses/reinforcement-learning/07-cliff-spaghetti.svg)

The accounting above, photographed: sixty real late-training episodes per agent, epsilon still on. Q-learning's tight red bundle *is* its value function's opinion (the edge is optimal); the x marks are the tax collected on that opinion. SARSA's blue arc is the same epsilon paid almost nowhere dangerous.

## Why SARSA needs the quintuple

The name is the update's signature: $(s, a, r, s', a')$ — you cannot update until the *next action is chosen*, because the target contains it. Look at the harness's training loops and you'll see the structural difference: SARSA's loop carries `a` across iterations (choose-act-choose-update), Q-learning's chooses fresh each step (act-update-choose). Implementing the loop wrong — updating with a freshly drawn action that then isn't taken — silently produces **Expected SARSA**'s noisy cousin and washes out the experiment.

## Expected SARSA, the bridge

Replace SARSA's sampled $Q(s', a')$ with its expectation under the behaviour policy:

$$
r + \gamma \sum_{a'} \pi_\varepsilon(a' \mid s')\, Q(s', a')
$$

Same on-policy answer, no sampling variance from the action draw. Set the policy inside the expectation to greedy and the formula *becomes* Q-learning — the two families are ends of one dial. (Try it: it's a three-line edit of your `sarsa_update`, and its curve lands between the two.)

## Where each shows up in the wild

- **Off-policy (Q-learning lineage)**: DQN and descendants; anything with a replay buffer — old data was generated by an old policy, so learning from it *requires* off-policy targets.
- **On-policy (SARSA lineage)**: policy-gradient methods including PPO — module 9 onward — must evaluate the current policy's own behaviour; stale data becomes wrong, which is why PPO collects fresh rollouts every update.
- The cliff lesson generalizes as: **on-policy methods are conservative around their own exploration noise**. In robotics, where "falling off the cliff" is a broken robot, that conservatism is often the feature that makes training survivable.
