# Assembling the Model

## The block

```python
def forward(self, x, cos, sin):
    x = x + self.attn(self.norm1(x), cos, sin)
    x = x + self.ffn(self.norm2(x))
    return x
```

Two things must be exactly right.

**Pitfall:** The residual adds the *unnormalized* `x` — `x + sublayer(norm(x))`, never `norm(x) + sublayer(norm(x))`. The whole benefit of pre-norm is that the residual stream is an unobstructed additive path from input to output; normalizing what flows into the addition destroys it.

**Gotcha:** Each sublayer gets its own norm. Reusing one norm module for both positions ties their learned scales together. It trains — slightly worse — and is nearly invisible, which is what makes it a good seeded bug.

## The model

```python
def forward(self, ids):
    x = self.embed(ids)
    for block in self.blocks:
        x = block(x, self.cos, self.sin)
    x = self.norm_f(x)              # mandatory in pre-norm
    return x @ self.embed.weight.T  # tied head
```

**Pitfall (the final norm is not optional):** The residual stream's magnitude grows with depth in a pre-norm model, so without a final normalization the logits are scaled by an arbitrary depth-dependent factor. The model may still train, so a falling loss will not reveal the omission. Check the RMS of the hidden state entering the head instead.

**Weight tying** as `x @ self.embed.weight.T`. Because it is the same tensor, the gradient it receives is the sum of the embedding-lookup path and the output-projection path — the branch-sum rule showing up in production code.

## From ids to logits, with shapes

Take one sequence of four tokens, a vocabulary of five, and $d = 8$:

| Stage | Shape | Meaning |
|---|---|---|
| `ids` | `(1, 4)` | four integers |
| `x = embed(ids)` | `(1, 4, 8)` | one vector per token |
| after every block and `norm_f` | `(1, 4, 8)` | same shape, now with context |
| `embed.weight.T` | `(8, 5)` | one column per vocabulary entry |
| `logits` | `(1, 4, 5)` | five scores at *each* position |

A **logit** is a raw score, not a probability. `logits[0, 2]` holds five scores for the token that follows position 2. Softmax turns them into probabilities, and `F.cross_entropy` does that step itself, so pass it logits.

For a three-word vocabulary with scores `[2, 0, 0]`, softmax gives about `[0.79, 0.11, 0.11]`. If the correct class is 0, the loss is $-\ln 0.79 \approx 0.24$. If it is class 1, the loss is $-\ln 0.11 \approx 2.24$. Equal scores give $\ln 3 \approx 1.10$ whichever class is correct.

## The shift

Next-token prediction means position $t$ predicts token $t+1$. For `ids = [7, 2, 9, 4]`:

| Logits at position | Tokens it can see | Label |
|---|---|---|
| 0 | 7 | 2 |
| 1 | 7, 2 | 9 |
| 2 | 7, 2, 9 | 4 |
| 3 | 7, 2, 9, 4 | none, so drop it |

So drop the **last** logits and the **first** label. Both sides now have $S-1 = 3$ rows. After flattening a batch, logits are `(B*(S-1), V)` and labels are `(B*(S-1),)`.

There are two equivalent conventions and mixing them is a real bug:

```python
# Convention A: shift inside the loss
logits = model(ids)                      # (B, S, V)
loss = F.cross_entropy(
    logits[:, :-1].reshape(-1, V),
    ids[:, 1:].reshape(-1),
)

# Convention B: shift in the data loader
x, y = tokens[:-1], tokens[1:]
loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
```

**Pitfall:** Do not do both. A double shift trains position 0 to predict 9 instead of 2: two tokens ahead. No particular loss value gives this away. On one memorized sequence the loss can still reach nearly zero, while generation skips tokens.

**Gotcha:** `F.cross_entropy` does *not* shift anything for you. That is a persistent myth, and it is worth being sure about because an interviewer may float it to see whether you know.

## The initialization check

| Vocabulary | $\ln V$ |
|---|---|
| 32,000 | 10.37 |
| 50,257 | 10.82 |
| 128,000 | 11.76 |
| 256,000 | 12.45 |

**Key idea:** With small initial weights, the logits are all close to zero, so softmax is close to uniform. Each token gets probability about $1/V$, and the loss is about $-\ln(1/V) = \ln V$.

Diagnosing from the deviation:

- **Much higher**: the logits are too large, so the model is confidently wrong. Check the initialization and the scale entering the head.
- **Clearly lower**: suspect labels equal to inputs. In the module 12 model, removing the shift gives 5.07 at step 0, against $\ln 512 = 6.24$.
- **Near $\ln V$**: the logit scale is plausible, and nothing more. In that same model, an inverted mask, a double shift, and a missing final norm each still start near 6.24.
- **Near $\ln V$ but never moves** — the gradient is not reaching the parameters. A `detach` in the wrong place, a `no_grad` block, or parameters missing from the optimizer.

## Overfitting one batch

> **Key idea:** The second-fastest diagnostic. Take one batch, turn off dropout and weight decay, and train until the loss is essentially zero. This module's model does it within 300 steps; other sizes and learning rates will differ.
>
> If it cannot, suspect the model, the loss, or the optimizer settings before blaming the amount of data. If it can, you know gradients flow and the model can fit *that objective*. You do not yet know it is the right objective, so also generate from the model and test causality.

## Initialization

Modern LMs use a normal initialization with $\sigma = 0.02$, plus one refinement worth knowing: the projections that write *into* the residual stream — the attention output and the FFN down projection — are scaled by $1/\sqrt{2L}$.

The reason is variance accumulation. Each of $2L$ sublayers adds its output into the residual stream. Without the correction, the stream's variance grows linearly in depth, so deep models start with badly scaled activations. GPT-2 used this scaling, and it remains a common choice.
