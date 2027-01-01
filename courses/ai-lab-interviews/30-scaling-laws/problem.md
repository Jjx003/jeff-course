# Scaling Laws

A scaling law is a curve fitted to many small training runs so you can predict the loss of a larger run before paying for it. Interviewers like the topic because the reasoning fits in a short conversation, and the follow-ups show whether you understand the trade-off or only remember "20 tokens per parameter".

## What gets asked

- What did Kaplan conclude, and what did Chinchilla change?
- What does compute-optimal mean, and why do deployed models depart from it?
- You have $10^{23}$ FLOPs. What model do you train, and on how much data?
- Why does the loss curve have an irreducible term?
- How do you use scaling laws to make a decision *before* running the big model?
- What breaks scaling laws?

## Start with one budget

Three symbols carry the whole module:

- $N$: number of model **parameters**.
- $D$: number of training **tokens** processed.
- $C$: total training compute in **FLOPs**, meaning floating-point operations. (FLOP/s is a speed; FLOPs here is an amount.)

Training costs about 6 FLOPs per parameter per token: 2 for the forward pass (one multiply, one add) and roughly 4 for the backward pass. So

$$C \approx 6ND$$

A 10B model on 200B tokens costs $6 \times 10^{10} \times 2\times10^{11} = 1.2\times10^{22}$ FLOPs. A 20B model on 100B tokens costs exactly the same. **With $C$ fixed, every extra parameter is paid for with fewer tokens.** The question is which split gives the lowest loss.

## The parametric form

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

$L$ is the predicted loss on held-out text, in nats per token (cross-entropy using the natural log). $A$, $B$, $E$, $\alpha$ and $\beta$ are fitted constants. Each term has a plain meaning:

- $E \approx 1.69$ is the **irreducible loss**: what the fit predicts would remain with unlimited parameters and data. It estimates the unpredictability of the text itself, so it depends on the dataset and tokenizer.
- $A/N^{\alpha}$ is the loss from a model too small to represent the distribution.
- $B/D^{\beta}$ is the loss from having seen too little data.

The exponents say how slowly each penalty shrinks. With $\alpha \approx 0.34$, doubling $N$ multiplies the size penalty by $2^{-0.34} \approx 0.79$. With $\beta \approx 0.28$, doubling $D$ multiplies the data penalty by $2^{-0.28} \approx 0.82$. These rates are similar, so neither resource is worth buying alone: the best split grows $N$ and $D$ at roughly the same rate. That is the Chinchilla result.

![Two panels. Left: loss against parameter count at four fixed compute budgets, each curve U-shaped with a marked minimum. Right: tokens per parameter against training compute, showing the published parametric fit's optimum rising from about 30 to 95, the paper's 20:1 headline as a flat line, and four Llama models plotted for comparison.](/courses/ai-lab-interviews/scaling-laws.svg)

Read the left panel along one curve. On the left end the model is too small; on the right end it is large but starved of tokens. The minimum is the compute-optimal model for that budget.

## The reframe that matters

Compute-optimal means **lowest loss for a given training budget**. It says nothing about the cost of using the model afterwards.

If you will serve a model heavily, a smaller model trained well past the compute-optimal point can be much cheaper overall. Tokens per parameter, $D/N$, shows how far past:

| Model | Tokens / parameters | $D/N$ |
|---|---|---|
| Llama-2-70B | 2T / 70B | 29 |
| Llama-3-70B | 15T / 70B | 214 |
| Llama-3-8B | 15T / 8B | 1875 |

The small model is pushed hardest because its cheap serving cost is the reason it exists. Explaining *why* the ratio varies is a better answer than reciting 20.
