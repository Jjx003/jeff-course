# Deeper: Goodhart Dynamics and the Economics of β

## Anatomy of the hack

Watch the phase-A curves closely and you'll see the hack has *stages*. Early: proxy and quality rise together — the proxy is doing its job, steering toward `e`/`t`/`a`-rich English-ish strings. Middle: the curves decouple — the optimizer discovers that pure letter-value beats letter-value-plus-structure. Late: quality is in freefall while proxy asymptotes at its argmax.

This mirrors measured behaviour at scale (Gao et al. 2022): reward-model score versus true human preference follows an inverted U as optimization pressure grows. **Proxies are locally aligned and globally exploitable** — the correlation that justified the proxy was measured on the reference distribution, and optimization is precisely the process of leaving that distribution. The practical rule that falls out: a proxy's trustworthiness is a function of *how far you've moved from where it was validated* — which is what KL measures. The leash isn't a hack; it's the correlation's warranty terms, enforced.

## Why the penalty is per-sample, not computed exactly

True $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ sums over all $26^8 \approx 2 \times 10^{11}$ strings — intractable even here, hopeless at vocab$^{1000}$. But KL is an expectation under $\pi_\theta$:

$$
\mathrm{KL} = \mathbb{E}_{y \sim \pi_\theta}\left[\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)\right]
$$

so the sampled log-ratio is an unbiased single-sample estimate, and folding it into each sample's reward gives the optimizer the true penalty *in expectation*. This is the same move as every estimator in this course: replace an intractable sum with the samples you were already drawing. (Individual estimates can be negative — the policy visiting a string the reference likes *more* — even though true KL never is. Harmless: the expectation is what's optimized.)

## The closed form, and reading β as a price

Module 12 asserted that reward-minus-β-KL has a closed-form optimum. This is the course's last derivation, and its shortest-per-consequence: four lines that contain DPO.

> **Derivation (the KL-regularized optimum):** Maximize $\mathbb{E}_{y \sim \pi}[r(y)] - \beta\,\mathrm{KL}(\pi \| \pi_{\text{ref}})$ over distributions $\pi$. Write the objective per-outcome and add a Lagrange multiplier $\lambda$ for the constraint $\sum_y \pi(y) = 1$:
>
> $$
> \mathcal{L} = \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi_{\text{ref}}(y)} + \lambda\Bigl(\sum_y \pi(y) - 1\Bigr).
> $$
>
> Differentiate with respect to a single $\pi(y)$ and set to zero:
>
> $$
> r(y) - \beta\bigl(\log \tfrac{\pi(y)}{\pi_{\text{ref}}(y)} + 1\bigr) + \lambda = 0
> \;\;\Longrightarrow\;\;
> \pi^*(y) = \pi_{\text{ref}}(y)\, e^{r(y)/\beta} \big/ Z,
> $$
>
> with $Z$ absorbing the constants into normalization. Solve the boxed result for $r$ instead — $r(y) = \beta \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \log Z$ — and you are holding DPO's equation: *any* policy is the KL-optimum of the reward given by its own log-ratio to the reference. That is the observation that lets DPO cancel the reward model out of preference learning entirely.

Apply it here concretely. The proxy gap between `e` and a median letter is roughly 0.5–0.9 per position; at $\beta = 0.2$, tilting toward `e` is worth paying up to ~3–4 nats of per-letter drift where the reference doesn't mind, but nowhere near enough to buy `eeeeeeee` — whose reference probability is astronomically small (the `e→e` transition is rare in the count table, and seven of them compound). At $\beta = 0.01$ the exponent $r/\beta$ is enormous and the reference factor is noise: hack proceeds. At $\beta = 5$ the exponent flattens: you've frozen the reference and the proxy buys nothing. The reference numbers (proxy 0.77, quality held) are the economics clearing at 0.2.

![Two panels against KL penalty strength beta on a log axis, computed by running this lab's training at eight beta values. Left: final proxy reward falls monotonically from 0.96 toward the reference level as beta grows, while true quality starts collapsed at 0.21, peaks above the reference around beta 0.2 to 0.4, and returns to reference level at large beta. Right: distinct samples out of 64 sit near 1 of 64 below beta 0.05, then jump to essentially all-distinct by beta 0.2.](/courses/reinforcement-learning/14-beta-sweep.svg)

That figure is your three-run experiment completed: the same training at eight values of $\beta$. Read the green curve's shape carefully — it is an inverted U. Too little leash and the proxy eats the quality (Goodhart); too much and RL buys nothing; and in the usable middle the proxy genuinely *helps*, pushing quality slightly above the reference. That inverted U is the same curve Gao, Schulman & Hilton measured with 25 reward models at scale, here reproduced by a table of logits in a few seconds. The right panel is the canary: diversity dies at the $\beta$ where the collapse begins, one notch before quality follows.

Two further facts the closed form hands you for free:

- **The optimum can never emit what the reference gives zero probability.** Smoothing in `REF_LOGITS` (`+0.5`) matters: with hard zeros, entire regions are unpurchasable at any β.
- **β and reward scale trade off exactly** — doubling all rewards and doubling β is a no-op. "What β?" is meaningless without "on what reward scale?"; the per-length normalization in your `kl_shaped_reward` is scale bookkeeping, not decoration.

## The same leash elsewhere

- **PPO-RLHF**: per-token KL folded into the reward, exactly your formula with a critic on top.
- **DPO**: solve the closed form for $r$, plug into the preference model, and the loss optimizes preferences *at fixed implicit β*. The log-ratio you implemented is its reward. KL leash as objective, not penalty.
- **Verifiable-reward training (RLVR/GRPO)**: reward is a checker, not a learned proxy — but the leash persists in practice, because drift still costs fluency and because checkers have their own Goodhart surface (special-casing tests, degenerate formats). When the reward can't be fooled about *correctness*, hacking migrates to whatever the reward doesn't measure. The metric that catches it is still "quality of things the reward is silent about" — your true-quality curve, renamed.

## Diversity as the canary

Note which metric moved *first* in phase A: distinct-sample count starts falling before true quality visibly collapses. Concentration precedes catastrophe — the policy narrows onto the exploit before the exploit fully expresses. Production pipelines watch entropy/diversity for the same reason miners watched canaries: it dies first, while there's still time to stop. Your phase-B check ("kept far more diversity than the hacked policy") is that monitoring practice, graded.
