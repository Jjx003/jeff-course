# Parameters

## Count a tiny model first

A parameter is one learned number. A matrix of shape $(4, 4)$ holds $4\times4=16$ of them.

Take a toy transformer with width $d=4$, $L=2$ layers and a vocabulary of $V=10$ tokens.

| Part | Shapes | Parameters |
|---|---|---|
| Attention, one layer | four $(4,4)$ matrices: $W_Q, W_K, W_V, W_O$ | $4\times16=64$ |
| Feed-forward (FFN), one layer | $(4,16)$ then $(16,4)$ | $64+64=128$ |
| One whole layer | | $192$ |
| Two layers | | $384$ |
| Embedding table | $(10,4)$: one row per token | $40$ |
| **Total** | | **424** |

Now replace the numbers with symbols:

- Attention has four $d\times d$ matrices: $4d^2$.
- The standard FFN expands to width $4d$ and comes back: $d\cdot4d+4d\cdot d=8d^2$.
- Each layer therefore has $12d^2$, and there are $L$ layers.
- The embedding table adds $Vd$.

$$N \approx 12Ld^2 + Vd$$

Check it on the toy: $12\cdot2\cdot16+10\cdot4=424$.

In code:

```python
def params(L, d, V, tied=True):
    return 12 * L * d**2 + (1 if tied else 2) * V * d
```

**Tied** means the output layer reuses the embedding table. If it has its own table, count $2Vd$.

## Corrections for real models

The formula assumes ordinary attention and an FFN with $8d^2$ parameters. Adjust it when a model differs:

- **Grouped-query attention (GQA)** uses $H$ query heads but only $G$ key/value heads. $W_K$ and $W_V$ shrink by $G/H$, while $W_Q$ and $W_O$ do not. Attention becomes $2d^2+2d^2(G/H)$. At $G/H=1/8$ that is $2.25d^2$, so the layer falls from $12d^2$ to $10.25d^2$, about 15%.
- **Wider FFNs** add parameters. Use the model's real hidden width when you know it.
- **RMSNorm** usually adds only $2d$ per layer, which you can ignore here.
- **Mixture of experts (MoE)** stores several FFNs and runs only a few for each token. With $E$ experts, each the size of the original FFN, stored FFN parameters grow by $E$; compute grows only with the number of experts used. Keep stored and active parameters separate.

## Practice estimates

| Model | $L$ | $d$ | $V$ | $12Ld^2$ | $Vd$ | Estimate | Actual |
|---|---|---|---|---|---|---|---|
| GPT-2 small | 12 | 768 | 50,257 | 85M | 39M | 124M | 124M |
| Llama-2 7B | 32 | 4096 | 32,000 | 6.44B | 0.13B | 6.6B | 6.7B |
| Llama-2 70B | 80 | 8192 | 32,000 | 64.4B | 0.26B | 64.7B | 69B |

The Llama models have untied output layers, so their second $Vd$ closes some of the gap. The 70B model also uses GQA, which removes $1.75d^2$ per layer, and a wider FFN with $10.5d^2$ rather than $8d^2$. Together: $2.25d^2+10.5d^2=12.75d^2$ per layer, or about 68.5B before embeddings.

An estimate within 10% is normally enough, provided you can explain the difference.

# FLOPs

## Why one matrix costs 2 FLOPs per parameter

Suppose one token's vector has 2 numbers and a weight matrix $W$ has shape $(2,3)$. The product has 3 outputs. Each output needs 2 multiplications, one per input, and then adds the results. Overall, each of the 6 weights is used in one multiplication and about one addition: about $2\times6=12$ FLOPs.

The same holds at any size: a forward pass costs about **2 FLOPs per parameter per token**.

Training also needs the backward pass. Write a linear layer as

$$Y = XW$$

with $X$ of shape $(S,d_{in})$, $W$ of shape $(d_{in},d_{out})$ and $Y$ of shape $(S,d_{out})$. Let $G_Y$ be the gradient of the loss with respect to $Y$, with the same shape as $Y$. Backpropagation computes two products:

- $G_YW^\top$: the gradient for the input, which is passed to the previous layer.
- $X^\top G_Y$: the gradient for the weights, which the optimizer uses.

Each has the same three dimensions as the forward product, so each costs about the same: 2 FLOPs per parameter per token. Forward 2 plus backward 4 gives 6.

$$C \approx 6ND$$

$N$ is the parameter count, $D$ is the total number of training tokens and $C$ is the total work in FLOPs. For an MoE model, use active parameters for $N$.

Inference runs only the forward pass, so it costs about $2N$ FLOPs per token.

## What the rule leaves out

Attention also multiplies activations by activations. Those products use no parameters, so $6ND$ misses them.

For one layer and a sequence of $S$ tokens, the score matrix $QK^\top$ costs about $2S^2d$ FLOPs, and applying the weights to $V$ costs another $2S^2d$. Divide by $S$ to get $4Sd$ per token. Backward costs twice the forward, so training takes $12Sd$ per token per layer.

A causal model needs only the lower half of the table, because tokens do not look ahead. That halves the cost to $6Sd$, or $6LSd$ per token over $L$ layers. Compare it with $6N\approx72Ld^2$:

$$\frac{6LSd}{72Ld^2}=\frac{S}{12d}$$

| Width $d$ | Context $S$ | Extra attention work, relative to $6N$ |
|---|---|---|
| 8192 | 4096 | 4% |
| 8192 | 131,072 | 133% |

**Pitfall:** At 4k context you can usually ignore this term. At 128k it can exceed the parameter work. State the exclusion when you quote $6ND$. Code that computes the full square rather than the causal half costs $12LSd$ per token, twice this estimate.

## Worked: how long does a pretraining run take?

Time is work divided by speed. Hardware never sustains its advertised peak, so multiply peak speed by **model FLOPs utilization (MFU)**, the fraction of the peak spent on the model's estimated FLOPs.

> **Worked example:** Train a 70B model on 2 trillion tokens with 1024 H100s. Assume a peak of 990 TFLOP/s each in bf16, and 40% MFU.
>
> Work, in FLOPs:
>
> $$C = 6 \times (7\times10^{10}) \times (2\times10^{12}) = 8.4\times10^{23}$$
>
> Useful speed, in FLOP/s:
>
> $$1024 \times (9.9\times10^{14}) \times 0.4 = 4.1\times10^{17}$$
>
> Time:
>
> $$t = \frac{8.4\times10^{23}}{4.1\times10^{17}} \approx 2.0\times10^{6}\ \text{s} \approx 24\ \text{days}$$
>
> The division by 86,400 seconds per day is the last step. The estimate excludes failures, evaluation and restarts.

**Key idea:** The 40% is an assumption, not a property of the GPU. About 30–50% is a reasonable planning range for a large, tuned run. At 20% this run would take 48 days. A low value is a reason to check communication, data loading, batch size and how the model is split across GPUs.

# Memory

![Stacked bars showing training memory for a 7B model under five strategies, split into weights, gradients, optimizer state and activations, against an 80 GB line.](/courses/ai-lab-interviews/training-memory.svg)

## Training state: 16 bytes per parameter

One fp32 number takes 4 bytes and one bf16 number takes 2. For a single parameter, this course's mixed-precision setup stores:

| Item | Why it exists | Bytes |
|---|---|---|
| fp32 master weight | accumulates small updates accurately | 4 |
| bf16 working weight | used by the fast matrix multiplies | 2 |
| bf16 gradient | produced by the backward pass | 2 |
| fp32 first moment $m$ | Adam's average of gradients | 4 |
| fp32 second moment $v$ | Adam's average of squared gradients | 4 |
| **Total** | | **16** |

For 7B parameters: $7\times10^9\times16=112$ GB. It does not fit on an 80 GB GPU, even before activations.

**Gotcha:** Plain fp32 training is also 16 bytes: weight 4, gradient 4, moments 8. Mixed precision does not shrink this *per-parameter state*. It speeds up the matrix multiplies and roughly halves activations stored in bf16. Implementations vary: PyTorch autocast, for example, normally keeps fp32 weights and fp32 gradients and makes temporary bf16 copies.

To reduce the state, change one row at a time:

- **8-bit Adam** stores each moment in about 1 byte: $4+2+2+1+1=10$ bytes, or 70 GB for 7B.
- Also dropping the fp32 master gives $2+2+1+1=6$ bytes, or 42 GB, with a risk of losing small updates.
- **LoRA** freezes the base model and trains small added matrices. Only the added part needs gradients and moments.
- **ZeRO** splits the state across GPUs rather than shrinking the total. Stage 1 splits optimizer state (here the master and moments, 12 of the 16 bytes). Stage 2 also splits gradients, and stage 3 also splits the working weights.

## Activation memory

An activation is an intermediate result saved in the forward pass because the backward pass needs it. Training saves several per layer, each containing $b\times S\times d$ numbers:

$$M_{act} \approx s \cdot b \cdot S \cdot d \cdot L$$

Here $s$ is the total **bytes saved per layer for each (token, channel) position**. It is roughly 10–30 for typical implementations that do not store the attention scores.

**Example.** For a 7B model with $b=1$, $S=4096$, $d=4096$ and $L=32$, $bSdL=5.4\times10^8$. If $s=20$ bytes, activations take about 11 GB. The true value could be half that or 50% more. Measure it if the decision is close.

Batch size and sequence length change activation memory but not the 16 bytes per parameter. That is why a smaller batch helps when activations cause an out-of-memory error, and does nothing when the parameter state alone is too large.

**Gradient checkpointing** saves only some activations and recomputes the rest. With 64 layers in 8 groups, you keep 8 group boundaries, then recompute and hold one group of 8 layers at a time. You hold about 16 layers' worth rather than 64. In general, $K$ groups need about $K+L/K$, which is smallest at $K=\sqrt L$. Memory grows as $O(\sqrt L)$. The price is up to one extra forward pass: work rises from 6 to about 8 units, or 33%.

**Logits** have shape $(b,S,V)$: one score for every vocabulary entry at every position. At $b=8$, $S=4096$, $V=128{,}000$ in fp32:

$$8\times4096\times128{,}000\times4\ \text{bytes}\approx16.8\ \text{GB}$$

That is one tensor. Computing the loss in chunks avoids holding all of it at once.

## Inference

Serving needs no gradients or optimizer state:

$$M = \text{weights} + \text{KV cache} + \text{working memory}$$

The **KV cache** saves each past token's keys and values so they are not recomputed for every new token. For one token in one layer, you store $G$ heads × $d_h$ numbers for the key and the same for the value:

$$\text{KV bytes} = \underbrace{2}_{K,V} \cdot L \cdot G \cdot d_h \cdot b \cdot S \cdot \text{bytes per number}$$

## Worked: serving Llama-2-70B at 128k context

> **Worked example:** Use the model's geometry at 128k context as an exercise. Assume bf16, $L=80$, $G=8$, $d_h=128$.
>
> **Weights:** $70\times10^9\times2$ bytes = 140 GB. That needs at least two 80 GB GPUs.
>
> **Cache for one token:** $2\times80\times8\times128\times2=327{,}680$ bytes, about 0.33 MB.
>
> **Cache for one sequence:** $327{,}680\times131{,}072\approx43$ GB.
>
> Two GPUs have $160-140=20$ GB left, so they cannot hold one full sequence. Four GPUs have $320-140=180$ GB left, enough on paper for $180/43\approx4$ sequences. If only 90% of memory is usable, 148 GB is left, enough for three.

**Batch 32** at this length would need $32\times43\approx1375$ GB of cache. With 140 GB of weights and 72 GB usable per GPU, that is at least 22 GPUs. Here the cache, not the weights, sets the cost.

Multi-head latent attention (MLA) stores one compressed vector instead of separate keys and values. DeepSeek-V3 stores 576 numbers per layer per token. A GQA model with $G=8$ and $d_h=128$ stores $2\times8\times128=2048$.

![Two panels showing KV cache size against context length and against batch size, for MHA, GQA and MQA, with an HBM headroom line.](/courses/ai-lab-interviews/kv-cache-growth.svg)

# Arithmetic Intensity

## Is the GPU waiting for math or for memory?

A GPU has two speed limits: how quickly it calculates and how quickly it reads memory. To see which one applies, count the FLOPs done for each byte read.

Generate one token with a bf16 model at batch size 1. Each parameter needs 2 bytes read and takes part in 2 FLOPs. That is 1 FLOP per byte. At batch size 8, the same weight read serves 8 sequences: 16 FLOPs for 2 bytes, or 8 FLOP per byte.

> **Definition (arithmetic intensity):**
>
> $$I = \frac{\text{FLOPs performed}}{\text{bytes read from memory}}$$

An H100 can do about $990\times10^{12}$ FLOP/s and read about $3.35\times10^{12}$ bytes/s. Dividing gives the **ridge point**:

$$\frac{990}{3.35}\approx295\ \text{FLOP per byte}$$

Below 295, the GPU waits for memory (memory-bound). Above it, calculation is the limit (compute-bound).

- **Decode** generates one token per sequence at a time. For bf16 weights alone, intensity is about the batch size. At batch 1 the GPU can use at most about $1/295=0.3\%$ of its peak.
- **Prefill** processes the prompt's tokens together. A 2000-token prompt reuses each weight about 2000 times per read, so it is usually compute-bound.

This simple model counts only weight reads. Decode also reads the KV cache, separately for every sequence, which lowers the intensity further at long context.

**Key idea:** Many serving methods follow from this limit. Batching shares each weight read. Quantization reads fewer bytes. GQA shrinks the cache. Speculative decoding checks several proposed tokens in one pass.

![A roofline plot for an H100 with prefill and several decode batch sizes placed on it by arithmetic intensity.](/courses/ai-lab-interviews/roofline-decode.svg)
