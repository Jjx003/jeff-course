# Deeper: The Token MDP and the Math of the Leash

The main article claimed that a language model is already an RL policy. That claim is only useful if you can say precisely what the state, the action and the reward are, because each algorithm from earlier in the course assumes something specific about them. So first the translation, one RL object at a time; then the pieces of math the next two labs lean on — how a sequence's log-probability splits into per-token terms, where the KL leash comes from, and exactly what GRPO's advantage is.

## The token MDP, spelled out

| RL object | Language modeling instance |
|---|---|
| state $s_t$ | the prompt + tokens generated so far |
| action $a_t$ | the next token (vocabulary-sized discrete space) |
| policy $\pi_\theta(a \mid s)$ | the model's next-token softmax |
| transition $P(s' \mid s, a)$ | deterministic: append the token |
| episode | one full generation, ended by EOS or length cap |
| reward | usually 0 per token, score at the end |

Two structural quirks matter. **Transitions are deterministic** — all environment stochasticity in RL-for-LLMs comes from the policy's own sampling, which is why generation temperature interacts with training. And **the action space is huge but every episode ends** (hundreds of tokens for a chat reply, thousands to tens of thousands for a long reasoning rollout), with a single reward at the end — opposite of the maze. Monte Carlo returns, with no bootstrapping, are the norm here even though these horizons are long: a learned per-token value is hard to fit when the state is a half-written answer, and the deterministic transitions plus a baseline computed from several responses to the same prompt keep the variance manageable.

The bigram lab compresses the state to one previous character. That's a 1-token context window — a real, if tiny, language model, with every formula unchanged.

## Sequence log-probs decompose

$$
\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

This chain-rule identity is why everything is implementable: sequence-level quantities (the reward's credit, the KL drift) all become per-token sums. Your module 14 `sequence_logprob` is this equation as a for-loop.

## The KL penalty, from three angles

**As implemented.** True KL between two transformers' sequence distributions is intractable (it sums over every possible response); pipelines use the per-sample estimate

$$
\widehat{\mathrm{KL}} = \log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)
$$

for each sampled $y$. PPO-style RLHF folds it into the reward, token by token; GRPO instead adds a KL estimate to the loss. In expectation over $y \sim \pi_\theta$ this is exactly $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$. A single sample's estimate is positive exactly when the policy now gives $y$ more probability than the reference did (and can be negative when it gives less) — "drift, priced." That sign remark is about this estimator, often called $k_1$. GRPO (DeepSeekMath, arXiv 2402.03300) uses a different per-token estimator instead, Schulman's $k_3$: writing $\rho = \pi_{\text{ref}}(y_t \mid \cdot)/\pi_\theta(y_t \mid \cdot)$ for the probability ratio of the sampled token, it uses $\rho - \log \rho - 1$. Because $\mathbb{E}_{\pi_\theta}[\rho] = 1$, its expectation is $\mathbb{E}[-\log \rho]$, the same KL, so it is still unbiased; and because $\log \rho \le \rho - 1$ for every $\rho > 0$, no single sample can be negative.

**As regularization.** The objective $\max_\pi \mathbb{E}[r] - \beta\,\mathrm{KL}(\pi \| \pi_{\text{ref}})$ has a closed-form optimum:

$$
\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}
$$

— the reference distribution, *reweighted* by exponentiated reward. The optimum is constitutionally incapable of putting mass where the reference has none. $\beta$ interpolates: $\beta \to \infty$ freezes the reference; $\beta \to 0$ hands the optimizer the keys. That closed form is also the first line of the DPO derivation: solve it for $r$, substitute into the preference likelihood, and the reward model cancels out of the loss. DPO is this equation, run backwards.

**As information budget.** $\mathrm{KL}$ in nats is how much "distributional novelty" the tuning is allowed to spend. Treating it as a budget is standard practice: pipelines track the KL to the reference throughout training and raise $\beta$ or stop early when it grows past the budget they chose. When you set $\beta$ in module 14, you are pricing novelty.

## Why reward hacking is the default, not the anomaly

A reward model is a function fit to on-distribution comparisons. RL optimization is a *distribution-shifting adversary*: it seeks inputs that maximize the function, and maxima of neural networks off-distribution are... creative. This is Goodhart's law with a gradient: **any proxy, optimized hard enough, decouples from its target** — and RL is the hardest optimizer pointed at the proxy. Empirically documented failure modes: sycophancy (the RM likes agreement), verbosity (the RM likes length), format fetishes (the RM likes lists), and — in verifiable-reward settings — editing the tests. The design responses are the KL leash, early stopping on KL budget, RM ensembles, and iterated re-collection of preferences on the new distribution. The leash you'll build is the first and load-bearing one.

## GRPO's advantage, precisely

For prompt $x$, sample $G$ responses; with rewards $r_1 \ldots r_G$:

$$
A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}
$$

then apply the score-function gradient with $A_i$ on every token of response $i$. Next module's char-LM lab computes exactly this advantage — whitened batch baseline, sequence-level advantage broadcast to tokens. Full GRPO wraps it in more machinery, and the pieces are worth knowing by name:

- **A clipped ratio.** Each token's term is PPO's clipped $\min\bigl(\rho A_i,\ \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon) A_i\bigr)$ with $\rho = \pi_\theta / \pi_{\text{old}}$, the ratio of the current policy's probability for the token to that of the policy that sampled the batch, and $\epsilon$ a small clip width such as 0.2 (not epsilon-greedy's $\varepsilon$). The clip lets a batch of samples be reused for several updates.
- **Per-response token averaging.** Each response's token terms are averaged ($\tfrac{1}{|o_i|}\sum_t$) before averaging over the group, so long responses don't dominate by sheer length.
- **KL in the loss, not the reward.** A per-token KL estimate to $\pi_{\text{ref}}$, weighted by $\beta$, is subtracted from the objective directly.

When a paper says "we use GRPO," you may legitimately think: *module 13's advantage, inside PPO's clipped objective.*
