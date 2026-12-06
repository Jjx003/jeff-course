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

> **Key idea:** SARSA and Q-learning are not two tricks; they are the course's two Bellman equations, each paid for in samples. Everything downstream — the safe route vs the edge route, replay legality, the freshness requirement of PPO (Proximal Policy Optimization, the policy-gradient method behind most RLHF, previewed at the end of module 10 and unpacked in module 16) — is a consequence of *which equation* a method samples, which is always the first thing to identify in any TD algorithm you meet.

## Two questions, two algorithms

Every TD control method answers: *toward what policy's value am I updating?*

- **SARSA (on-policy)** evaluates the policy generating the data — epsilon-greedy, fumbles included. It converges toward $Q^{\pi_\varepsilon}$: the value of the actual, imperfect behaviour. Greedy-with-respect-to-that is the best policy *for an agent that will keep fumbling*.
- **Q-learning (off-policy)** evaluates the greedy policy regardless of behaviour. It converges toward $Q^*$: the value of a hypothetical flawless executor.

Neither is "more correct." They answer different questions, and the cliff is engineered so the answers separate on screen.

## The expected-value accounting

Take the cell one step above the middle of the cliff, and the action "move right" (along the edge). Under epsilon-greedy with $\varepsilon = 0.1$, roughly 1 in 40 moves from an edge cell ends in the cliff (epsilon 0.1, one of four random actions is "down"). Cost per edge step ≈ $0.025 \times 100 = 2.5$ extra, paid on each of the ten edge cells — versus a detour that costs 2 extra steps *total* via row 1 (the second row from the top), or 4 via the top row, row 0. SARSA's target samples those fumbles, so the edge row's values absorb the tax and the argmax flips away from the edge. In the lab it goes all the way to the top row, 17 steps (return −17): row 1 is still one random "down" away from the edge row, and with $\varepsilon = 0.1$ SARSA prices that in too. Compare the two tables at episode 800: Q-learning's edge-row values are exactly minus the steps to the goal (−12 at the left end), while SARSA's are roughly 6 to 10 points worse on the ten cells that sit above the cliff (−19 at the left end). Q-learning's max never samples the fumble — "down" simply loses the max — so the edge stays priced as if perfection were available.

The same accounting answers the problem page's prediction question. With $\varepsilon = 0.01$ the fumble tax drops 10×: ten edge steps at $0.0025 \times 100 = 0.25$ each now cost about 2.5 in total, still more than row 1's 2-step detour. So SARSA's route can slide down to row 1 but never onto the edge, while Q-learning's, already optimal, cannot move at all. The Answer on the problem page has the measured routes across seeds. As $\varepsilon \to 0$ the two algorithms literally become the same algorithm.

![Two panels of the cliff grid, each with sixty late-training episode trajectories drawn as translucent jittered trails. Q-learning's red bundle runs tight along the row just above the cliff with red x marks scattered where episodes fell in — 14 of 60. SARSA's blue bundle arcs through the top rows and shows a single fall.](/courses/reinforcement-learning/07-cliff-spaghetti.svg)

The accounting above, photographed: sixty real late-training episodes per agent, epsilon still on. Q-learning's tight red bundle *is* its value function's opinion (the edge is optimal); the x marks are the tax collected on that opinion. SARSA's blue arc is the same epsilon paid almost nowhere dangerous.

## Why SARSA needs the quintuple

The name is the update's signature: $(s, a, r, s', a')$ — you cannot update until the *next action is chosen*, because the target contains it. Look at the harness's training loops and you'll see the structural difference: SARSA's loop carries `a` across iterations (choose-act-choose-update), Q-learning's chooses fresh each step (act-update-choose). Implementing the loop wrong — updating with one freshly drawn action while behaving with another — is subtler than it looks. The update target has the same *average* as SARSA's (both average $Q(s', \cdot)$ under the epsilon-greedy policy), so the online returns barely move: over ten seeds, −24.4 against SARSA's −24.9, both far above Q-learning's −37.3. What breaks is the link between what the agent learns about and what it does. In 3 of those 10 seeds the final greedy policy wandered for all 200 steps without reaching the goal. Nothing in the averages warns you; only the greedy rollout does.

## Expected SARSA, the bridge

Replace SARSA's sampled $Q(s', a')$ with its expectation under the behaviour policy:

$$
r + \gamma \sum_{a'} \pi_\varepsilon(a' \mid s')\, Q(s', a')
$$

Same on-policy answer, no sampling variance from the action draw. Set the policy inside the expectation to greedy and the formula *becomes* Q-learning — the two families are ends of one dial. (Try it: it's a three-line edit of your `sarsa_update` — the unit check will then fail, since it tests the sampled target.) Its online curve does *not* land between the two: over ten seeds Expected SARSA averages −19.6 over its last 100 episodes, above SARSA's −24.9 and Q-learning's −37.3, and its greedy route is the 15-step row-1 route every time. Removing the action-sampling noise lets it price the edge accurately instead of pessimistically — the result Sutton & Barto report too (their figure 6.3).

## Where each shows up in the wild

- **Off-policy (Q-learning lineage)**: DQN and descendants; anything with a replay buffer — old data was generated by an old policy, so learning from it *requires* off-policy targets.
- **On-policy (SARSA lineage)**: policy-gradient methods (module 9 onward), PPO included, must evaluate the current policy's own behaviour, so data from an old policy goes stale. PPO's compromise: collect a fresh batch of rollouts, squeeze a few epochs of updates out of it while a clipped probability ratio keeps the policy close to the one that collected the data, then throw the batch away and collect again.
- The cliff lesson generalizes as: **on-policy methods are conservative around their own exploration noise**. In robotics, where "falling off the cliff" is a broken robot, that conservatism is often the feature that makes training survivable.
