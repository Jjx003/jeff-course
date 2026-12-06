# Deeper: Three Mechanisms Worth Owning

## Why offline Q-learning inflates, made concrete

You can run this argument entirely in module 6's notation.

> **Derivation (the overestimation spiral):** Suppose the dataset contains state $s'$ with only action $a_1$ ever taken, and the network (or table with generalization) guesses $Q(s', a_2)$ as its true value $q_2$ plus a zero-mean error $\xi$. The backup for any transition into $s'$ uses
>
> $$ \max\bigl(Q(s',a_1),\ Q(s',a_2)\bigr) = \max\bigl(Q(s',a_1),\ q_2 + \xi\bigr), $$
>
> and $\mathbb{E}[\max(x, q_2 + \xi)] \ge \max(x, q_2)$ by Jensen — the max of a noisy guess is biased upward, and *only* upward. Online, choosing $a_2$ generates a corrective sample; offline, no correction ever arrives, so the inflated value propagates backward through every Bellman backup that can reach $s'$, recruiting more inflated maxes as it goes. The spiral is the deadly triad's off-policy leg taken to its limit: infinitely off-policy, zero feedback.
>
> Every offline-RL method is an answer to "how do we make the max stop selecting unbacked guesses": subtract a penalty growing with action-novelty (CQL), restrict the argmax to actions the data supports (BCQ-style), or drop the max entirely and imitate high-return behaviour (return conditioning).

> **Intuition:** Online RL is science — conjecture boldly, experiment, be refuted. Offline RL is scholarship — no experiments allowed, so bold conjectures are exactly the failure mode, and the virtue is staying within what the sources support. The math above is just that sentence with a Jensen inequality in it.

## Imagination's error budget

A learned model with one-step error $\delta$ (in some divergence between predicted and true next-state distributions) supports rollouts whose value estimates degrade roughly like the discounted, compounding bound

$$
\bigl|V_{\text{model}} - V_{\text{true}}\bigr| \;\lesssim\; \frac{2\gamma\, \delta\, r_{\max}}{(1-\gamma)^2},
$$

the $(1-\gamma)^{-2}$ announcing that long-horizon imagination is *quadratically* punishing — one $(1-\gamma)$ for error accumulating per step, one for value summing over steps. This single expression organizes most model-based design: Dreamer's short imagined horizons bootstrapped by a learned value (cut the effective horizon), ensembles (know your $\delta$ locally and imagine only where it is small), and MuZero's value-equivalent modeling (shrink what "error" even means to the planning-relevant slice). It is also module 6's TD-vs-MC trade re-derived one level up: bootstrap early inside the dream for exactly the reason you bootstrapped early in reality.

> **Pitfall:** An RL optimizer inside a learned model is an *adversary* to that model: it seeks reward, and a model error that looks like reward is indistinguishable from reward. This is module 14's Goodhart mechanism with the world model as the proxy — "the map is not the territory" said of physics instead of preference. Treat "my agent found an exploit in my simulator" as the model-based sibling of `eeeeeeee`.

## Intrinsic rewards, and the noisy-TV theorem-shaped fact

Curiosity formalized as *prediction error* — how badly a learned model predicts the next observation, or its features, from your own action — has a failure you can state precisely: a source of irreducible randomness (a TV showing static; a slot machine) has permanently high prediction error, hence permanent intrinsic reward, hence an agent that watches static forever. The fix family separates *epistemic* novelty (reducible by learning — reward this) from *aleatoric* noise (irreducible — ignore this): random network distillation rewards error against a *fixed*, deterministic random target, so its error shrinks as a state becomes familiar however random the world's dynamics are; ensemble disagreement rewards where models diverge, which noise alone does not sustain. The bandit-vocabulary summary: UCB's bonus worked because it measured *your ignorance*, not the world's dice. Every sound curiosity signal is an estimate of the same distinction, and every unsound one is a noisy TV waiting to be found.

## A closing map, by module

| Course idea | Its frontier form | Where it strains |
|---|---|---|
| exploration bonus (02) | RND, count bonuses, Go-Explore | novelty proxies, noisy TVs |
| known-model planning (04) | world models, MuZero, foundation simulators | compounding error, model exploitation |
| TD bootstrapping (06) | every deep critic; imagination bootstraps | deadly triad at scale |
| on/off-policy split (07) | replay stacks vs PPO/GRPO; offline RL as limit | uncorrected optimism offline |
| policy gradient + baseline (09–10) | PPO, GRPO and descendants | credit over 10⁴-step horizons |
| token-MDP RL (12–13) | reasoning models, agentic RL | reward design for open-ended work |
| Goodhart + leash (14) | RLVR hacking, model exploitation, drift control | goals with no checker |

One column of classics, one of frontiers, one of open problems — and every row is something you have now touched with your own code.
