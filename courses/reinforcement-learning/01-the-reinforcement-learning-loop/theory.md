# Deeper: The Formal Frame

## Markov Decision Processes

The loop from the main article, formalized, is a **Markov Decision Process** (MDP): a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ of states, actions, a transition kernel $P(s' \mid s, a)$, a reward function, and a discount. Concretely, an MDP is a *graph*:

![A three-state MDP drawn as a graph: circles for the states Charged, Low, and Dead, small black dots for the actions work and recharge, and labeled edges fanning out from each action with transition probabilities and rewards — working while Charged pays plus 2 and risks dropping to Low, working while Low pays plus 2 but dies with probability 0.4 for minus 10, and recharging costs 1 and returns to Charged. Dead is terminal with value zero.](/courses/reinforcement-learning/01-mdp-graph.svg)

The espresso robot above is small enough to solve in your head, and the caption's numbers make the course's central move concrete: whether the Low robot should squeeze out one more job is not a judgment call, it's an *arithmetic* question about expected discounted futures — and the answer (recharge, despite the cost) already shows the flavor of every policy this course will compute.

The load-bearing word is **Markov**: the current state contains everything relevant about the past.

> **Definition (Markov property):** $P(s_{t+1} \mid s_t, a_t) = P(s_{t+1} \mid s_0, a_0, \ldots, s_t, a_t)$ — conditioning on the whole history adds nothing beyond the current state and action.

Nothing about history helps beyond what the state already encodes. This is an assumption about how you *define* the state, not a fact about the world. A cart-pole state of $[x, \dot{x}, \theta, \dot{\theta}]$ is Markov; just $[x, \theta]$ is not — you'd need the previous frame to infer the velocities. When RL fails in practice, "the state wasn't really Markov" is on the shortlist of suspects.

## Why discounting exists

Three separate justifications, all pulling the same direction:

1. **Mathematical**: with $\gamma < 1$ and bounded rewards, the infinite sum $\sum_k \gamma^k r_k$ converges, so "expected return" is well-defined even for never-ending tasks.
2. **Behavioural**: it encodes impatience — reward now beats reward later, uncertainty compounds with horizon.
3. **Algorithmic**: $\gamma$ sets an effective horizon of roughly $1/(1-\gamma)$ steps ($\gamma = 0.99 \to$ ~100 steps). Shorter horizons mean lower-variance learning targets, at the price of myopia.

A useful mental model: $\gamma$ is the probability the episode "survives" each step; the return is what you expect to collect before an invisible coin flip ends the world.

## Episodic vs continuing, terminal states

This course's tasks are **episodic**: they end (goal reached, pole dropped, string finished), then reset. The bookkeeping convention that makes all the math work is that a **terminal state has value zero** — no future, no value.

> **Pitfall (the classic RL bug):** You will implement "terminal means no future" repeatedly as the `(1 − done)` mask in TD targets — and forgetting it is the single most common way RL code fails. Value leaks out through the end of the episode, the agent hallucinates reward beyond the end of the world, and training quietly diverges. Every coding lab in this course unit-tests this mask specifically — it is that common a failure.

## The reward hypothesis

The field runs on a bet, stated by Sutton: *everything we mean by goals can be expressed as maximization of expected cumulative reward*. It is a productive bet — it turns "want" into arithmetic — but the fine print matters. The agent optimizes the reward you *wrote*, not the goal you *meant*, and any gap between the two is an open invitation. Module 14 stages this failure on purpose so you can watch what optimization pressure does to a misspecified objective. Keep the phrase "the map is not the territory" loaded; in RL the reward is the map.

## Notation used throughout the course

| Symbol | Meaning |
|---|---|
| $s, a, r, s'$ | state, action, reward, next state |
| $\pi(a \mid s)$ | policy: probability of $a$ in $s$ |
| $G_t$ | return from time $t$: $\sum_{k \ge 0} \gamma^k r_{t+k+1}$ |
| $V^\pi(s)$ | expected return from $s$ under $\pi$ |
| $Q^\pi(s,a)$ | expected return from $s$ taking $a$, then following $\pi$ |
| $V^*, Q^*$ | the same, under the best possible policy |
| $\alpha$ | learning rate / step size |
| $\varepsilon$ | exploration probability in epsilon-greedy |

## Where the labs' environments sit

Everything in this course is small on purpose: state spaces you can heatmap, policies you can print. That is not a toy limitation — it is the regime where you can *see* the algorithms, and every idea transfers upward unchanged. Q-learning on a 48-cell grid and DQN on Atari differ in the function approximator, not the update rule. REINFORCE on a 27×26 logits table and RLHF on a 70B-parameter transformer differ in the policy's plumbing, not the gradient. Learn the mechanics where they're visible; scale is someone else's module.
