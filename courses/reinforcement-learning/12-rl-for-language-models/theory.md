# Deeper: The Token MDP and the Math of the Leash

## The token MDP, spelled out

| RL object | Language modeling instance |
|---|---|
| state $s_t$ | the prompt + tokens generated so far |
| action $a_t$ | the next token (vocabulary-sized discrete space) |
| policy $\pi_\theta(a \mid s)$ | the model's next-token softmax |
| transition $P(s' \mid s, a)$ | deterministic: append the token |
| episode | one full generation, ended by EOS or length cap |
| reward | usually 0 per token, score at the end |

Two structural quirks matter. **Transitions are deterministic** — all environment stochasticity in RL-for-LLMs comes from the policy's own sampling, which is why generation temperature interacts with training. And **the action space is huge but the horizon is short** (hundreds of steps, not millions) — opposite of the maze, and part of why Monte Carlo returns (no bootstrapping) are tolerable here when they weren't for long-horizon control.

The bigram lab compresses the state to one previous character. That's a 1-token context window — a real, if tiny, language model, with every formula unchanged.

## Sequence log-probs decompose

$$
\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

This chain-rule identity is why everything is implementable: sequence-level quantities (the reward's credit, the KL drift) all become per-token sums. Your module 14 `sequence_logprob` is this equation as a for-loop.

## The KL penalty, from three angles

**As implemented.** True KL between sequence distributions is intractable; pipelines use the per-sample estimate

$$
\widehat{\mathrm{KL}} = \log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)
$$

for each sampled $y$, usually folded into the reward per-token. In expectation over $y \sim \pi_\theta$ this is exactly $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$. Positive where the policy now favors things the reference found unlikely — "drift, priced."

**As regularization.** The objective $\max_\pi \mathbb{E}[r] - \beta\,\mathrm{KL}(\pi \| \pi_{\text{ref}})$ has a closed-form optimum:

$$
\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}
$$

— the reference distribution, *reweighted* by exponentiated reward. The optimum is constitutionally incapable of putting mass where the reference has none. $\beta$ interpolates: $\beta \to \infty$ freezes the reference; $\beta \to 0$ hands the optimizer the keys. That closed form is also the first line of the DPO derivation: solve it for $r$, substitute into the preference likelihood, and the reward model cancels out of the loss. DPO is this equation, run backwards.

**As information budget.** $\mathrm{KL}$ in nats is how much "distributional novelty" the tuning is allowed to spend. Treating it as a budget is standard practice: pipelines monitor KL-per-token and target single-digit nats for a whole response. When you set $\beta$ in module 14, you are pricing novelty.

## Why reward hacking is the default, not the anomaly

A reward model is a function fit to on-distribution comparisons. RL optimization is a *distribution-shifting adversary*: it seeks inputs that maximize the function, and maxima of neural networks off-distribution are... creative. This is Goodhart's law with a gradient: **any proxy, optimized hard enough, decouples from its target** — and RL is the hardest optimizer pointed at the proxy. Empirically documented failure modes: sycophancy (the RM likes agreement), verbosity (the RM likes length), format fetishes (the RM likes lists), and — in verifiable-reward settings — editing the tests. The design responses are the KL leash, early stopping on KL budget, RM ensembles, and iterated re-collection of preferences on the new distribution. The leash you'll build is the first and load-bearing one.

## GRPO's advantage, precisely

For prompt $x$, sample $G$ responses; with rewards $r_1 \ldots r_G$:

$$
A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}
$$

then apply the score-function gradient with $A_i$ on every token of response $i$. Compare with your char-LM lab's `reinforce_step`: it is the same computation, symbol for symbol — whitened batch baseline, sequence-level advantage broadcast to tokens. The differences at scale are engineering (importance ratios and clipping because updates are minibatched off slightly-stale samples, per-token KL folded in) rather than conceptual. When a paper says "we use GRPO," you may now legitimately think: *module 13, with a bigger table.*
