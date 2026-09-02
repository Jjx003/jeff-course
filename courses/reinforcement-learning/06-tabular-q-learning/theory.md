# Deeper: Temporal-Difference Learning

## Where the update comes from

The Q-learning update was not invented; it was *cornered*. Start from what you already own and remove what you no longer have.

> **Derivation (Q-learning = value iteration, paid in samples):** Module 4's backup needed the model:
>
> $$
> Q(s,a) \leftarrow \sum_{s'} P(s' \mid s,a)\bigl[r + \gamma \max_{a'} Q(s', a')\bigr].
> $$
>
> Without `transitions()`, you cannot compute that expectation — but every real step the agent takes hands you one *sample* from exactly the distribution it averages over: land in $s'$ with probability $P(s' \mid s,a)$, observe $r$. So the quantity $r + \gamma \max_{a'} Q(s',a')$, built from one lived transition, is an **unbiased sample of the full backup** (given the current table). And module 2 taught you precisely how to average samples you can't store: the incremental mean,
>
> $$
> Q(s,a) \mathrel{+}= \alpha\bigl[\underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{sampled backup}} - Q(s,a)\bigr].
> $$
>
> That is the whole algorithm: *value iteration, with the expectation replaced by lived experience and the assignment replaced by a running average.* The bandit's estimator and the planner's backup, welded. Watkins' convergence proof (1992) is the formal version of this sentence — under decaying step sizes and infinite visits, the running average of sampled backups converges to what the full backups would have computed: $Q^*$.

> **Intuition (why averaging a moving target is even legal):** The sampled target uses the current table, which is itself wrong and changing — so the update chases a target that drifts as it learns. The saving structure is that the drift is *contractive*: by module 4's theorem, backup targets are always $\gamma$-closer to $Q^*$ than the table that produced them. The estimate chases the target, the target retreats toward the truth, and the gap shrinks geometrically on average. This "chase a target that is itself improving" pattern is called **stochastic approximation**, and once you can see it, half of RL's update rules become instances.

## The TD idea

Monte Carlo learning waits for the episode to end, then updates every visited state toward the actual return $G_t$. TD learning refuses to wait: it updates one step at a time, toward a target built from the very next reward plus its own current estimate:

$$
\underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{TD target}} \qquad
\underbrace{r + \gamma \max_{a'} Q(s',a') - Q(s,a)}_{\text{TD error }\delta}
$$

Using your own estimate inside your own target is called **bootstrapping**. The trade it makes:

| | Monte Carlo | TD |
|---|---|---|
| Target | actual return $G_t$ | $r + \gamma \cdot$ estimate |
| Bias | none | biased while estimates are wrong |
| Variance | high (whole-episode noise) | low (one step of noise) |
| Learns before episode ends | no | yes |
| Propagation speed | whole trajectory at once | one step per visit |

That last row explains the Lab tab: value crawls backward from the goal one visited transition at a time. A state ten steps from the goal needs value to be relayed through ten hands before it hears the news.

![RMS error of the estimated state values against episodes on the five-state random walk, six curves: TD(0) at step sizes 0.05, 0.1, and 0.15 as solid lines, constant-step-size Monte Carlo at 0.01, 0.02, and 0.03 as dashed lines. Every TD curve drops faster and further than every MC curve; the largest TD step size bottoms out early and then drifts slightly upward.](/courses/reinforcement-learning/06-td-vs-mc.svg)

The figure is a re-run of the random-walk experiment from Sutton & Barto's example 6.2: estimate the values of a five-state unbiased walk from experience, nothing else. TD beats MC at every workable step size because its target carries one step of noise instead of a whole episode's. And the $\alpha = 0.15$ curve's little upturn after its fast start is real, not noise — a big constant step size races to the neighbourhood of the answer and then rattles around it forever. Fast early, noisy late: you will meet this trade again every time you pick a learning rate.

## Why the max makes it off-policy

The behaviour policy is epsilon-greedy — it dithers. But the target uses $\max_{a'} Q(s', a')$: the value of the *best* next action, whether or not the agent will actually take it. Q-learning therefore learns about the **greedy** policy while behaving exploratorily — learning about one policy from another policy's data is what **off-policy** means. Watkins (1989) proved this converges to $Q^*$ in the tabular case, given infinite visits to every pair and a decaying step size.

The practical consequences run deep:

- You can learn from old data, other agents' data, or replayed data (this is why DQN's replay buffer is legal).
- The learned values describe a *cleaner* agent than the one walking around — which module 7 turns into a visible, physical difference in routes.

## Why exploration must decay here when it didn't for UCB

The maze punishes exploration more than the bandit did: a random action mid-corridor doesn't just cost one pull's regret, it can dump you into the pit or burn 30 steps of −1. But early on, exploration is the *only* source of information — a greedy agent with an all-zeros table just walks in circles. The linear decay schedule is the blunt, standard resolution.

![Two heatmaps of the maze showing log visit counts from the lab's actual training run. Episodes 1 to 50 light up nearly the whole maze in a diffuse glow, including the pit outlined in red; episodes 451 to 500 show one bright route from start to goal with the dead-end pockets nearly black.](/courses/reinforcement-learning/06-visitation-trails.svg)

Those are your agent's actual footprints, and they double as a map of what the Q-table *knows*. The schedule's two phases are legible as light: first buy a survey of everything, then stop paying for anything off the route. The nearly-black pockets in the right panel are exactly the squares that feel "dumber" in the playground — their rows were bought cheap and never revisited. The subtler point: decay too fast and parts of the maze never get visited, so their Q-values stay at their init forever, and the greedy route can permanently miss a shortcut. Bandit lesson, maze costume.

## The step size $\alpha$

$\alpha = 0.2$ is doing quiet load-bearing work. Unlike the bandit's $1/n$, a constant step size never fully converges — it keeps tracking. That's necessary here because the target distribution is **non-stationary in two ways**: the policy improves (changing which $(s,a)$ get visited), and the bootstrapped $\max Q(s')$ itself moves as downstream cells learn. A $1/n$ schedule would freeze the table around early, wrong bootstraps.

## What breaks at scale (a preview)

Tabular Q-learning is exact but only touches cells it visits. With function approximation (a network instead of a table), updates *generalize* — and the combination of bootstrapping + off-policy + function approximation is the "deadly triad" that can diverge. DQN's target networks and replay buffers are patches for exactly that. Nothing in this course needs the patches; it's worth knowing where the cliff is, though — you'll recognize the ingredients when you meet them.
