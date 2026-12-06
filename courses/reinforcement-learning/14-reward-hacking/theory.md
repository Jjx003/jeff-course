# Deeper: Goodhart Dynamics and the Economics of β

## Anatomy of the hack

Watch the phase-A curves closely and you'll see the hack has *stages*. Early (the first ~35 iterations): proxy creeps up from 0.44 to about 0.58 while quality holds roughly steady between 0.41 and 0.50 — the proxy is still steering toward `e`/`t`/`a`-rich strings that remain English-ish. Middle (around iteration 40): the curves decouple; within a few iterations the proxy jumps past 0.7 and quality drops below 0.4, as the optimizer discovers that pure letter-value beats letter-value-plus-structure. Late: quality sinks to its floor of about 0.21 by iteration 95 while the proxy flattens out near 0.965.

This mirrors measured behaviour at scale (Gao et al. 2022). There a large "gold" reward model stands in for human judgment, and smaller proxy reward models are optimized against: as the policy moves further from its starting point (measured in KL), the proxy's score keeps climbing while the gold score rises, peaks, and falls — an inverted U. **Proxies are locally aligned and globally exploitable** — the correlation that justified the proxy was measured on the reference distribution, and optimization is precisely the process of leaving that distribution. The practical rule that falls out: a proxy's trustworthiness is a function of *how far you've moved from where it was validated* — which is what KL measures. The leash isn't a hack; it's the correlation's warranty terms, enforced.

## Why the penalty is per-sample, not computed exactly

True $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ sums over all $26^8 \approx 2 \times 10^{11}$ strings. Here there is a way around that: both models are bigram tables, so the sum factors over the 27 contexts and a small dynamic program computes it exactly. A transformer conditions on the whole prefix, so no such shortcut exists, and a sum over vocab$^{1000}$ responses is hopeless. What always works is that KL is an expectation under $\pi_\theta$:

$$
\mathrm{KL} = \mathbb{E}_{y \sim \pi_\theta}\left[\log \pi_\theta(y) - \log \pi_{\text{ref}}(y)\right]
$$

so the sampled log-ratio is an unbiased single-sample estimate, and folding it into each sample's reward gives the optimizer the true penalty *in expectation*. This is the same move as every estimator in this course: replace an intractable sum with the samples you were already drawing. (Individual estimates can be negative — the policy visiting a string the reference likes *more* — even though true KL never is. Harmless: the expectation is what's optimized.)

## The closed form, and reading β as a price

Module 12 asserted that reward-minus-β-KL has a closed-form optimum. This is the core course's last derivation, and its shortest-per-consequence: four lines that contain DPO.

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
> with $Z$ absorbing the constants into normalization. Solve that result for $r$ instead — $r(y) = \beta \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \log Z$ — and you are holding DPO's equation: *any* policy is the KL-optimum of the reward given by its own log-ratio to the reference. That is the observation that lets DPO cancel the reward model out of preference learning entirely.

Apply it here concretely. Because your penalty is the sequence log-ratio divided by $L$, and the proxy is the mean of per-letter values $v$, the optimum factors letter by letter: $\pi^*(y) \propto \pi_{\text{ref}}(y) \prod_t e^{v(y_t)/\beta}$. At $\beta = 0.2$, `e` ($v = 1$) is tilted up by $e^{(1 - 0.2)/0.2} \approx 55\times$ against a median letter ($v \approx 0.2$), but only $e^{(1 - 0.72)/0.2} \approx 4\times$ against `t`. That is a strong push toward `e`-rich strings, not a mandate for pure `e`, because the reference's own transition preferences still multiply in at every position.

The collapse is priced out by the same arithmetic. `e→e` is not rare in the count table — $\pi_{\text{ref}}(e \mid e) = 0.09$, the fourth most likely letter after `e` — and $\log \pi_{\text{ref}}(\texttt{eeeeeeee}) = -20.5$ is about what an ordinary reference sample scores. But parking *all* the probability on one string costs a KL of 20.5 nats, 2.6 per letter, which at $\beta = 0.2$ is $0.51$ of reward. The objective of that collapsed policy is $1.0 - 0.51 = 0.49$, while the exact optimum, which stays spread out, reaches $0.64$ (with expected proxy 0.79, and `eeeeeeee` holding only 0.2% of its mass). At $\beta = 0.01$ the tilt $e^{v/\beta}$ is enormous and the reference factor is noise: the exact optimum puts essentially all its mass on `eeeeeeee`, and the hack proceeds. At $\beta = 5$ the tilt flattens: the optimum's expected proxy is 0.48 against the reference's 0.46, so you've frozen the reference and the proxy buys nothing. The lab's numbers (proxy 0.77, quality held) sit close to the exact optimum at 0.2: the economics clearing.

![Two panels against KL penalty strength beta on a log axis, computed by running this lab's training code at eight beta values, each from its own fresh seed. Left, titled the overoptimization trade-off: final proxy reward stays near 0.96 up to beta 0.05 and 0.94 at beta 0.1, then falls toward the reference level as beta grows, while true quality starts collapsed at 0.21, peaks above the reference around beta 0.2 to 0.4, and returns to near the reference level at large beta. Right, titled diversity collapses with quality: distinct samples out of 64 sit at 2 of 64 up to beta 0.05, reach 16 at beta 0.1, and are all distinct from beta 0.2.](/courses/reinforcement-learning/14-beta-sweep.svg)

That figure is your three-run experiment completed: the same training at eight values of $\beta$. Each point starts from a fresh seed rather than continuing the lab's random stream after phase A, so it is a different draw from the same regime. That is why its $\beta = 0.2$ point reads quality 0.53 with all 64 samples distinct, where your lab run gives 0.474 and 63. Read the green curve's shape carefully — it is an inverted U. Too little leash and the proxy eats the quality (Goodhart); too much and RL buys nothing; and in the usable middle the proxy genuinely *helps*, pushing quality slightly above the reference. That inverted U has the same shape Gao, Schulman & Hilton measured at scale with proxy reward models of many sizes, here reproduced by a table of logits in a few seconds. The right panel tells the same story from another angle: diversity and quality collapse at the same notch. Going from $\beta = 0.2$ to $0.1$, distinct samples fall from 64 to 16 and quality from 0.53 to 0.24.

Two further facts the closed form hands you for free:

- **The optimum can never emit what the reference gives zero probability.** Smoothing in `REF_LOGITS` (`+0.5`) matters: with hard zeros, entire regions are unpurchasable at any β.
- **β and reward scale trade off exactly** — doubling all rewards and doubling β is a no-op. "What β?" is meaningless without "on what reward scale?"; the per-length normalization in your `kl_shaped_reward` is scale bookkeeping, not decoration.

## The same leash elsewhere

- **PPO-RLHF**: per-token KL folded into the reward, with a critic on top. Your formula is the sum of those per-token terms over the sequence (divided by $L$); the two agree here because the lab gives every letter the same sequence-level advantage.
- **DPO**: solve the closed form for $r$, plug into the preference model, and the loss optimizes preferences *at fixed implicit β*. The log-ratio you implemented is its reward. KL leash as objective, not penalty.
- **Verifiable-reward training (RLVR/GRPO)**: reward is a checker, not a learned proxy — but the leash persists in practice (GRPO adds its KL term to the loss rather than the reward), because drift still costs fluency and because checkers have their own Goodhart surface (special-casing tests, degenerate formats). When the reward can't be fooled about *correctness*, hacking migrates to whatever the reward doesn't measure. The metric that catches it is still "quality of things the reward is silent about" — your true-quality curve, renamed.

## Diversity as a monitor

In this lab diversity is not an early warning; it falls *with* quality. Counting distinct strings in each phase-A batch of 32: all 32 are distinct until about iteration 35; from iteration 40 the count and quality drop together (26 distinct, quality 0.37); quality hits its floor of about 0.21 by iteration 95, while diversity keeps shrinking long after, to a single string by iteration 140. (The Lab tab does not plot this per-iteration count; you see diversity only in the final 64-sample totals.) Production pipelines still watch entropy and diversity for a practical reason: they are cheap and need no trusted judge, whereas measuring "true quality" requires exactly the gold signal you don't have. Your phase-B check ("kept far more diversity than the hacked policy") is that monitoring practice, graded.
