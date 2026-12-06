# Multi-Armed Bandits

Ten slot machines. Each arm $k$ pays out $\mathcal{N}(\mu_k, 1)$, and the means are hidden. You get 2000 pulls. Every pull spent learning about a mediocre arm is a pull not spent on the best one — but never spending pulls on other arms means never being sure which one *is* best.

This is the exploration/exploitation trade-off with everything else stripped away: no states, no futures, no credit assignment. Just the question "which arm, given what I've seen?"

![Ten overlapping Gaussian reward-density curves, one per arm of the lab's bandit, with small triangles marking each hidden mean. The best arm is highlighted in green and its distribution overlaps heavily with all the others.](/courses/reinforcement-learning/02-arm-overlap.svg)

Those are your actual ten arms. Look at how much the curves overlap: a single pull from the best arm beats a single pull from the runner-up only ~77% of the time. That overlap is the entire reason this problem exists — one sample tells you almost nothing, so knowledge must be *purchased in bulk*, and the budget is finite.

By the end you will have two exploration strategies side by side, and a way to measure them — regret — that tells you which one is actually spending its budget well. Epsilon-greedy reappears inside both value-based labs that follow, and UCB's idea, a bonus paid for ignorance, returns at the research frontier in module 18.

## What to implement

Three `TODO` functions, in order:

1. `update_estimate` — the incremental sample mean: after every pull, `estimates[arm]` must equal the plain average of that arm's rewards so far, without storing them. One counter bump, one nudge toward the reward.
2. `select_epsilon_greedy` — with probability $\varepsilon = 0.1$ pick a random arm; otherwise the arm with the best current estimate.
3. `select_ucb` — untried arms first, then $\operatorname{argmax}_a \left[\hat{q}(a) + c\sqrt{\ln t / N(a)}\right]$: optimism proportional to ignorance.

The harness runs both agents for 2000 pulls each and prints deterministic checks: the incremental mean must be exact, epsilon-greedy must settle on the best arm, both agents must earn close to the best arm's mean, UCB must try every arm, and UCB must accumulate less regret than epsilon-greedy.

## Watch it in the Lab tab

Press **Run** and switch to the Lab tab (it opens automatically):

- The **bars** are your value estimates; the **amber ticks** are the true means your agent never sees. Watch the bars converge onto the ticks — fast for arms worth pulling, slowly and badly for arms epsilon-greedy abandons early. That asymmetry is the whole trade-off made visible: accuracy follows attention.
- The **pull counts** under the bars show where the budget went.
- The **cumulative regret** curves are the honest score: how much you left on the table versus an oracle that always pulls the best arm. Epsilon-greedy's regret grows as a straight line forever (it explores at a fixed rate even after it knows the answer). UCB's bends toward flat. That difference in *shape* — linear versus logarithmic — is the deepest fact in this module.

## Rules of engagement

Write the incremental mean from memory before peeking at the docstring formula — it's three tokens of algebra and it appears in every RL algorithm you'll ever implement, wearing different hats. If your regret curves look wrong, check `update_estimate` first: nine bandit bugs out of ten live there.
