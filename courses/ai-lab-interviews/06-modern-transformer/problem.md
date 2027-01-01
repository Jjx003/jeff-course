# The Modern Decoder-Only Transformer

A decoder-only transformer reads a sequence of tokens and, at every position, predicts the next one. Given `the cat sat`, it scores every word in its vocabulary three times: after `the`, after `the cat`, and after `the cat sat`.

Most parts of the original 2017 design have since been replaced. Interviewers ask about the replacements, and especially about *why* each one happened. By the end of this module you should be able to draw the modern version from memory in five minutes and give a reason for each part.

## The current default stack

Read the diagram from top to bottom. The shapes use four letters: $B$ sequences in a batch, $S$ tokens per sequence, $d$ numbers in each token's vector, and $V$ tokens in the vocabulary. With 1 sequence, 3 tokens and $d = 8$, the data goes from $(1, 3)$ token IDs to $(1, 3, 8)$ vectors. It keeps that shape through all $L$ blocks, then becomes $(1, 3, V)$ scores.

Inside a block, attention moves information between tokens, and the feed-forward network (FFN) processes each token separately. Each **+** adds a part's output to its input. The theory tab explains every other name here.

```mermaid
flowchart TD
  T["token ids (B, S)"] --> E["embedding (B, S, d)"]
  E --> B1["block 1"]
  B1 --> BD["... x L"]
  BD --> BN["block L"]
  BN --> FN["final RMSNorm"]
  FN --> LM["output head (tied to embedding)"]
  LM --> LG["logits (B, S, V)"]

  subgraph Block["one block, pre-norm"]
    direction TB
    X["x"] --> N1["RMSNorm"]
    N1 --> AT["GQA + RoPE + causal mask"]
    AT --> R1(("+"))
    X --> R1
    R1 --> N2["RMSNorm"]
    N2 --> FF["SwiGLU FFN"]
    FF --> R2(("+"))
    R1 --> R2
  end
```

| Component | 2017 original | Current default | One-line reason |
|---|---|---|---|
| Norm placement | Post-norm | **Pre-norm** | Gradients get a direct path to early layers, so deep stacks train more easily |
| Norm type | LayerNorm | **RMSNorm** | Same benefit, no mean subtraction, fewer ops and params |
| Position | Learned or sinusoidal absolute | **RoPE** | Scores depend on the distance between tokens; no fixed position table; easier to extend |
| Attention | MHA | **GQA** | Shrinks the KV cache by 4–8x at negligible quality cost |
| FFN | ReLU, 4d | **SwiGLU, 8d/3** | Gating gives better quality at the same parameter count |
| Bias terms | Everywhere | **Removed** | No measurable quality cost, slightly better stability |
| Output head | Separate | **Tied at small scale, untied at large** | Saves $Vd$ — 31% of GPT-2 small, under 1% of a 70B |

## What gets asked

- Implement multi-head causal self-attention. (Then: now make it GQA. Then: now add a KV cache.)
- Why divide by $\sqrt{d_k}$?
- Why pre-norm instead of post-norm?
- RMSNorm versus LayerNorm — what is dropped and why is it fine?
- Name every way of encoding position and give the trade-offs.
- How does RoPE work, and why does it extrapolate better than learned positional embeddings?
- MHA versus MQA versus GQA. What does each cost, and what does each buy?
- GQA shrinks the cache by sharing heads. What does MLA do instead, and why does RoPE complicate it?
- Why is the causal mask applied before the softmax and not after?
- What is weight tying and when does it matter?

## The one thing to over-prepare

Attention. It is the most commonly asked implementation. Aim to write causal multi-head self-attention from an empty file in under fifteen minutes, explaining each line: the reshape, the scaling, the mask and the head merge.

The next four modules have you build it, extend it into a full model, and then debug a broken one.
