# Deeper: The Formal Frame

## Markov Decision Processes

The loop from the main article, formalized, is a **Markov Decision Process** (MDP): a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ of states, actions, a transition kernel $P(s' \mid s, a)$, a reward function, and a discount. Concretely, an MDP is a *graph*:

![A three-state MDP drawn as a graph: circles for the states Charged, Low, and Dead, small black dots for the actions work and recharge, and labeled edges fanning out from each action with transition probabilities and rewards — working while Charged pays plus 2 and risks dropping to Low, working while Low pays plus 2 but dies with probability 0.4 for minus 10, and recharging costs 1 and returns to Charged. Dead is terminal with value zero.](/courses/reinforcement-learning/01-mdp-graph.svg)

The graph is a battery-powered robot that earns +2 per job and must decide when to recharge. A Charged robot can only work; a Low robot chooses between working and recharging. Whether the Low robot should squeeze out one more job is not a judgment call, it's an *arithmetic* question about expected discounted futures. The graph is small enough to settle that question by hand, with one rule you will derive properly in module 4: the value of a state is the expected reward of the next step plus $\gamma$ times the value of wherever that step lands you.

> **Derivation (solving the robot by hand):** Take $\gamma = 0.9$ and guess that a Low robot recharges, and write $V_C$ and $V_L$ for the values of Charged and Low under that plan. Working while Charged pays +2 and lands in Charged with probability 0.7, in Low with probability 0.3. Recharging costs 1 and always lands in Charged:
>
> $$V_C = 2 + 0.9\,(0.7\,V_C + 0.3\,V_L), \qquad V_L = -1 + 0.9\,V_C.$$
>
> Substitute the second equation into the first: $V_C = 1.73 + 0.873\,V_C$, so $V_C = 1.73 / 0.127 \approx 13.6$ and $V_L = -1 + 0.9 \times 13.6 \approx 11.3$.
>
> Now check the guess. One more job from Low pays +2, stays Low with probability 0.6, and with probability 0.4 kills the robot for an extra −10 (a total of −8) with no future after it:
>
> $$Q(\text{Low}, \text{work}) = 0.6\,(2 + 0.9 \times 11.3) + 0.4 \times (-8) \approx 4.1.$$
>
> That is far below the 11.3 that recharging is worth, so the guess is self-consistent: recharge, even though recharging costs and working pays. These are the caption's numbers, $V^*(\text{Charged}) = 13.6$ and $V^*(\text{Low}) = 11.3$.

The answer already shows the flavor of every policy this course will compute: the immediate reward points one way (work pays +2, recharging costs 1), and the discounted future points the other.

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

One wrinkle: the labs also stop an episode that runs too long (a step cap, `max_steps`). That is a *time limit*, not a real ending — the world would have continued — but the labs report it with the same `done` flag and treat it as terminal. It is a small, deliberate simplification: it biases the value of states the agent only reaches in very long, early episodes, and it disappears once the agent reaches the goal well inside the cap.

> **Pitfall (the classic RL bug):** You will implement "terminal means no future" repeatedly as the `(1 − done)` mask in TD targets. Forget it and value leaks out through the end of the episode: the agent credits itself with reward from beyond the end of the world. The bug is sneaky because it can be nearly invisible. In the gridworld labs the terminal cells are never updated and stay at exactly 0, so at a real ending a missing mask adds $\gamma \cdot 0$: labs 4 and 7 come out identical without it. Lab 6 shifts slightly, and only because of the step cap: an episode cut off by the cap is flagged `done` while its next state still holds value, so there the missing mask does add something. It bites hard as soon as terminal values are not pinned to zero — a nonzero initialization, or a neural network that generalizes into terminal states. That is why labs 4, 6, and 7 each unit-test the mask directly, with a nonzero value planted on the terminal state.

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
