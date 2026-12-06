# Deeper: The Triad's Mechanics and Search-as-Improvement

## Why linear function approximation already breaks

You don't need networks to see the divergence; two states and two features suffice to sketch the mechanism.

> **Derivation (the tail-chase, in one dimension):** Let one feature $w$ represent two states, with $V(s_1) = w$ and $V(s_2) = 2w$, and suppose the only transition observed is $s_1 \to s_2$ with reward 0 and no termination. The TD update is
>
> $$ w \;\leftarrow\; w + \alpha \left( \gamma \cdot 2w - w \right) \cdot \underbrace{1}_{\nabla_w V(s_1)} \;=\; \bigl(1 + \alpha (2\gamma - 1)\bigr)\, w. $$
>
> For $\gamma > 1/2$, every update *multiplies* $w$ by a factor greater than one: the estimate of $s_1$ chases twice itself, forever. Nothing here is exotic — it is the two-state example from Sutton & Barto §11.2, the mechanism Baird's seven-state counterexample scales up, and the reason "why don't you just use a network for Q" was an open problem for two decades. A table cannot do this, because updating $V(s_1)$ cannot move $V(s_2)$.

The three triad ingredients each map onto a piece of the derivation: function approximation is the shared $w$; bootstrapping is the $2w$ inside the target; off-policy is what lets the process avoid the corrective visits to $s_2$ that on-policy sampling would force. Remove any one and the geometry changes: on-policy linear TD provably converges (Tsitsiklis & Van Roy, 1997).

## DQN's patches as triad surgery

| Patch | Which leg it weakens | How |
|---|---|---|
| target network | bootstrapping | the target is a *constant* between syncs — inside each interval you are doing supervised regression, which is safe |
| experience replay | off-policy's data pathology | minibatches are i.i.d.-ish draws from a broad state mix, so no narrow slice of state space gets dragged around unchecked |
| double Q-learning | (not triad — the max) | $\max_a Q(s',a)$ over noisy values is biased up; using one network to pick $a^*$ and another to score it de-correlates the noise |

None of these is free: target networks add staleness, replay adds memory and makes the data *more* off-policy, and the interactions are still not fully understood theoretically. Deep value-based RL runs on managed instability — which is worth knowing before you wonder why your DQN reimplementation is temperamental. It is not you.

## PPO's clip, precisely

With ratio $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$ and advantage $A_t$, PPO ascends

$$
\mathbb{E}_t\left[\min\left(\rho_t A_t,\ \operatorname{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\right)\right].
$$

> **Intuition:** Read the $\min$ as pessimism about your own update. When $A_t > 0$ (good action), the objective stops rewarding increases in probability beyond $1+\epsilon$ — you may not cash in more than a small policy change per batch. When $A_t < 0$, decreases past $1-\epsilon$ stop counting. Once the ratio has moved past the clip boundary *in the direction the advantage favours*, that sample's gradient goes to zero, so the objective stops rewarding further movement; on the other side the unclipped term stays active and pulls back. It is a soft brake, not a hard wall — ratios can still drift past $1 \pm \epsilon$ over several minibatch epochs. It is module 7's on-policy staleness problem answered with a budget instead of a prohibition: reuse the batch, but only within an $\epsilon$-neighbourhood where the old data still speaks for the new policy.

The same ratio machinery is why RLHF and GRPO implementations can take several gradient steps per generation batch — sampling from a large LM is the expensive part, and clipped reuse is what makes the economics work.

## Search as policy improvement, made explicit

The policy improvement theorem from the main page says: act greedily with respect to a one-step lookahead on your current policy's values, and the new policy is at least as good everywhere. Module 4's policy iteration alternates exactly that step with evaluation. AlphaZero replaces "one step" with a tree search:

> **Key idea:** MCTS guided by $(\pi_\theta, V_\theta)$ produces visit counts that define a *better* policy than $\pi_\theta$ itself — search is a policy improvement operator you can crank at will. Training the network to match the search's visit distribution (cross-entropy) and outcome (value regression) is policy evaluation of the improved policy. Iterate: improvement (search) → evaluation (distill) → improvement against the better evaluations. Generalized policy iteration, with self-play manufacturing exactly the data the current policy needs.

Two details carry disproportionate weight. First, self-play makes the opponent a moving curriculum — always exactly as strong as you. Second, the value network kills the rollout: classic MCTS estimated leaves by playing random games to the end; AlphaZero just *asks the network*, which is module 6's "bootstrap instead of waiting for the real return" trade (TD versus Monte Carlo) at the leaf nodes of a search tree.

MuZero's move is then almost predictable from this course's vocabulary: if planning only ever consumes *values, policies, and rewards*, the learned model needs to predict only those. Its latent dynamics are trained end-to-end so that planning inside them works — a model of the environment judged solely by the quality of the plans it supports, not by pixel fidelity. Planning without a simulator; module 4 without `env.transitions`.

## Choosing a stack, the honest heuristic

- Cheap simulator, discrete actions, sample cost irrelevant → value-based (DQN family) or AlphaZero-style if a perfect model exists.
- Continuous control, moderate sample budget → off-policy actor-critic (SAC/TD3).
- Expensive samples, need stability more than efficiency, or a giant pretrained policy you must not wreck → PPO/GRPO with a KL leash — which is why LLM post-training landed there.

Every row is a trade among the three currencies this course priced: samples, stability, and compute per decision.
