# Kaplan (2020)

Kaplan et al. ran the first systematic study. These findings survived:

- Loss follows a **power law** in model size, data and compute: multiplying the resource by a fixed factor shrinks the reducible loss by a fixed factor, over many orders of magnitude.
- **Scale matters more than most architecture details.** Width versus depth is second-order compared with $N$ (parameters), $D$ (tokens) and $C$ (training FLOPs).
- Larger models are **more sample-efficient**: they reach a given loss in fewer tokens.

The conclusion that did not survive was how to spend extra compute. Kaplan recommended roughly $N \propto C^{0.73}$ and $D \propto C^{0.27}$. With 100x more compute, that means

- parameters: $100^{0.73} \approx 29$x more
- tokens: $100^{0.27} \approx 3.5$x more

So nearly all new compute went into a bigger model. Large models of the period followed that pattern: GPT-3 used 175B parameters on 300B tokens (1.7 tokens per parameter), and Gopher 280B on 300B (1.1).

**Pitfall (why the recommendation was off):** Hoffmann et al. pointed to the learning-rate schedule. Kaplan compared token counts using runs whose schedule did not match the number of tokens being evaluated. A checkpoint taken midway through a long schedule still has a high learning rate, so its loss is worse than that of a run *planned* to end there. Later analyses found other contributors, including counting only *non-embedding* parameters, which distorts small models, and weak optimizer tuning at small scale. The general lesson: a scaling law is only as good as the training recipe behind each point.

# Chinchilla (2022)

Hoffmann et al. matched the schedule to each run's length and estimated the best split in three ways:

1. **Fix model size, vary tokens.** At each compute level, see which model has the lowest loss.
2. **IsoFLOP profiles.** "Iso" means equal: fix compute, sweep model size, find the bottom of the U. This is the left panel of the overview figure.
3. **Fit $L(N,D)$** and minimize the formula.

**Key idea:** All three gave $N$ and $D$ growing at *nearly equal* rates, close to $C^{0.5}$ each. With 100x more compute, use about 10x the parameters and 10x the tokens. The practical summary is about **20 tokens per parameter**.

The demonstration was Chinchilla against Gopher at similar training compute:

| Model | $N$ | $D$ | $6ND$ |
|---|---|---|---|
| Gopher | 280B | 300B | $5.0\times10^{23}$ |
| Chinchilla | 70B | 1.4T | $5.9\times10^{23}$ |

Chinchilla won on most evaluations while being 4x smaller, so also about 4x cheaper per served token.

## Doing the arithmetic

> **Worked example (a budget of $10^{23}$ FLOPs):** Assume $D = 20N$ and substitute into the cost formula:
>
> $$C = 6N(20N) = 120N^2 \quad\Rightarrow\quad N = \sqrt{\frac{C}{120}}$$
>
> Then $10^{23}/120 = 8.33\times10^{20}$, and its square root is $2.9\times10^{10}$. So $N \approx 29$B parameters and $D = 20N \approx 580$B tokens.
>
> Check: $6 \times 2.9\times10^{10} \times 5.8\times10^{11} \approx 1.0\times10^{23}$.
>
> Mental shortcut: make the exponent even first. $833\times10^{18}$ has square root $28.9\times10^{9}$.

## Where the balance comes from

Suppose you shift 1% of a fixed budget from tokens to parameters. $N$ rises 1%, so the size penalty $A/N^\alpha$ falls by about $\alpha$ percent of itself. $D$ falls 1%, so the data penalty $B/D^\beta$ rises by about $\beta$ percent of itself. At the best split these cancel:

$$\alpha\,\frac{A}{N^{\alpha}} = \beta\,\frac{B}{D^{\beta}}$$

Solving that together with $C = 6ND$ gives

$$N \propto C^{\beta/(\alpha+\beta)} = C^{0.28/0.62} \approx C^{0.45}, \qquad D \propto C^{\alpha/(\alpha+\beta)} \approx C^{0.55}$$

Close to equal, but tokens grow slightly faster. That is why the parametric curve in the figure rises with compute while the 20:1 rule is flat. At $10^{23}$ FLOPs the published fit prefers about 19B parameters and 48 tokens per parameter, not 29B and 20. Use 20:1 as the quick rule, and say that the three methods do not agree on the exact ratio.

# Why Deployed Models Ignore This

Chinchilla optimizes **training** compute. Serving adds roughly $2N$ FLOPs per token processed, for as long as the model is used.

> **Worked example (same training budget, different model):** Spend about $10^{23}$ FLOPs in two ways, and predict loss with the published fit.
>
> | | 29B on 580B tokens | 8B on 2T tokens |
> |---|---|---|
> | Training, $6ND$ | $1.0\times10^{23}$ | $0.96\times10^{23}$ |
> | Predicted loss | 2.01 | 2.02 |
> | Serving, $2N$ per token | 58 GFLOPs | 16 GFLOPs |
>
> The smaller model gives up about 0.01 nats and is $58/16 \approx 3.6$x cheaper per token. The bottom of the U is flat, so moving somewhat left of it costs little.

Now compare a real quality gap. Model A is 70B on 1.4T tokens; model B is 7B on 2T tokens. Training costs $5.9\times10^{23}$ and $0.84\times10^{23}$ FLOPs. A is better, but suppose both clear your product's quality bar.

| Tokens served | A: 70B | B: 7B |
|---|---|---|
| 1 trillion | $1.4\times10^{23}$ | $1.4\times10^{22}$ |
| 100 trillion | $1.4\times10^{25}$ | $1.4\times10^{24}$ |

At 1 trillion tokens, A's training still costs more than its serving. At 100 trillion, serving costs 24x its training.

**Key idea:** Ask "how many tokens will we serve?" before choosing the model. At low volume, training cost dominates. At high volume, serving cost dominates, and the question becomes how much quality you will trade for a 10x cheaper token.

Training a small model far past compute-optimal is often called **over-training**; the name refers to compute, not overfitting. Llama-3-8B saw 15T tokens, or $1875/20 \approx 94$ times the Chinchilla ratio.

**Aside (the honest limitation):** Returns diminish. Going from 2T to 15T tokens, the data penalty for a fixed model shrinks only by $7.5^{-0.28} \approx 0.57$, and the size penalty $A/N^\alpha$ does not move at all. Where extra data stops paying for itself is an empirical question.

# Using Scaling Laws to Decide Things

This is the part closest to research work. Suppose a new attention variant improves a 100M model. Should you train it at 70B?

**The workflow:**

1. Train a ladder of small models, say 50M, 100M, 300M and 1B, with the change and with the baseline.
2. Fit a scaling law to each set.
3. Compare the *fitted curves*, not individual points.
4. Extrapolate to the target size, and state how far you are extrapolating.

**What this catches:** benefits that shrink with scale. Suppose the variant lowers loss by 0.04 at 50M, 0.03 at 100M, 0.015 at 300M and 0.005 at 1B. A single test at 100M says "ship it"; the trend says the gain is vanishing. One small comparison cannot separate "this helps" from "this helps small models".

**Caveats to volunteer:**

- Extrapolating more than about one order of magnitude past your largest fitted point is speculative. A 1B ladder supports claims near 10B, not firm claims at 70B.
- Every rung must be properly tuned, or you are fitting tuning mistakes.
- Scaling laws predict *loss*, not capability. Lower loss usually means better benchmarks, but the relationship is uneven. Some sudden jumps come from all-or-nothing metrics: a ten-step problem scored only on the final answer stays near zero until most steps are reliable.

# What Breaks Scaling Laws

**Data repetition.** Up to about 4 epochs (passes over the same data), repeated tokens are nearly as useful as fresh ones. Beyond that their value falls quickly toward zero, and further repetition can hurt. So $D$ in the formula means *fresh* tokens, or close to it.

**Data quality.** Filtering and mixing shift the whole curve. "How many tokens?" is incomplete without "of what?"

**Architecture changes.** A mixture-of-experts (MoE) model runs only some of its parameters for each token, so its compute follows *active* parameters, while total parameters still affect quality and memory. It needs its own fit.

**Post-training and test-time compute.** The law describes pretraining loss. Instruction tuning and reinforcement learning (RL) change capability with little pretraining compute, and letting a model generate more reasoning tokens is a separate axis with its own curves. Labs now divide compute among pretraining, RL and thinking longer at inference.

**Distillation.** A large model can act as a teacher for a small one. The student can beat a same-size model trained on raw data alone, so the size you serve no longer tells you how much compute went into it. Remember to count the teacher's training cost.
