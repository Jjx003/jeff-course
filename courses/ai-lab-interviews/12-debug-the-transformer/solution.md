# The Six Bugs

## 1. `causal_mask` uses `triu` instead of `tril`

```python
return torch.ones(seq, seq, dtype=torch.bool, device=device).triu()   # bug
return torch.ones(seq, seq, dtype=torch.bool, device=device).tril()   # fix
```

The mask is inverted: every token attends to itself and the *future*, never the past. For three tokens (1 = allowed):

```
triu (bug)    tril (fix)
1 1 1         1 0 0
0 1 1         1 1 0
0 0 1         1 1 1
```

Read row 0: the first token must see only itself, but the bug shows it token 1, which is exactly its label. At inference that future token does not exist.

Detected by probe 1, which compares the whole mask. The row sums are a quick readable hint: `[3, 2, 1]` here instead of `[1, 2, 3]`.

## 2. `split_heads` carves the sequence axis

```python
return x.view(b, n_heads, s, head_dim)                       # bug
return x.view(b, s, n_heads, head_dim).transpose(1, 2)       # fix
```

Both produce `(B, H, S, dh)`. The buggy version reinterprets the flat buffer so that "head 0" is the first `S/H` tokens rather than the first `dh` feature channels — heads become sequence chunks, and the round trip through `merge_heads` no longer returns the original tensor.

Work it through with two tokens, two heads, and `head_dim = 1`. Token a is `[a0, a1]`; token b is `[b0, b1]`.

| | Head 0 | Head 1 |
|---|---|---|
| Correct: one feature from each token | `[a0, b0]` | `[a1, b1]` |
| Buggy: one whole token per head | `[a0, a1]` | `[b0, b1]` |

Both are `(1, 2, 2, 1)`. But `merge_heads` takes the first entry from each head to rebuild position 0. Correctly that is `[a0, a1]`. With the bug it is `[a0, b0]`, so token b has leaked into position 0 *despite a correct mask*. That is why this bug also fails the causality probe.

No shape or exception warns you, and the loss can still fall to nearly zero on one sequence.

Detected by probe 2's round-trip and channel-slice checks.

## 3. Missing `1/sqrt(head_dim)`

```python
scores = q @ k.transpose(-2, -1)                       # bug
scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim) # fix
```

These scores are attention logits, not vocabulary logits. At `head_dim = 8` they are 2.83 times too large; at 128, 11.3 times. Two scores of 1 and 0 give weights of about 0.73 and 0.27. Multiply them by 2.83 and the weights become 0.94 and 0.06. Larger factors push softmax closer to one-hot, where its gradients become small. A tiny test model may hide a bug that hurts a large one.

Detected by probe 3, which compares against the fused kernel with an open mask so the comparison isolates the scalar.

## 4. RoPE applied to V

```python
v = apply_rope(v, cos, sin)   # bug: delete this line
```

Position should determine *which* tokens you attend to, not *what* is retrieved from them. Rotating V means the retrieved content is a position-dependent rotation of the value vector, which the model then has to spend capacity undoing.

Detected by probe 4, which compares the whole attention module to a reference that rotates Q and K only.

## 5. The final norm is never applied

```python
return x                # bug
return self.norm_f(x)   # fix
```

`self.norm_f` is constructed in `__init__` and never called. The logits then inherit whatever scale the residual stream happens to have.

Detected by probe 5, which measures the RMS of the hidden state entering the output head. Note that probe 7 — the `ln V` check — **passes** despite this bug, because the unnormalized hidden state is tiny here: RMS about 0.02 instead of 1. Tiny hidden values give logits near zero, softmax is nearly uniform, and the loss is $\ln V$. The check detects logits that are too large much better than logits that are too small.

## 6. The loss is not shifted

```python
return F.cross_entropy(logits.reshape(-1, vocab), ids.reshape(-1))                             # bug
return F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab), ids[:, 1:].reshape(-1))           # fix
```

Position `t` is trained to predict token `t` rather than token `t+1`. The task becomes copy-the-input, which is trivial: the model routes the current embedding straight to the output and the loss collapses to nearly zero.

For `ids = [7, 2, 9]`, the buggy pairs are 7→7, 2→2, 9→9. The correct pairs are 7→2 and 2→9; position 2 has no label.

Detected by probe 6, which uses **no model at all** — hand-built oracle logits for the next token should give loss ≈ 0, and oracle logits for the current token should give a large loss. The oracle puts 30 on one token and 0 on the rest. If that token is the label, loss ≈ 0; if the label is another token, loss ≈ 30. The buggy function reports these two results swapped. Building probes for a loss function in isolation is a habit worth having.

# The Lesson About Probe 9

Start from the solution, add back one bug at a time, and run the harness:

| Bug added | Loss at step 0 | After 300 steps | Greedy tokens matched |
|---|---|---|---|
| none | 6.22 | 0.0029 | 20 / 20 |
| loss not shifted | 5.06 | 0.0031 | 1 / 20 |
| inverted mask | 6.24 | 0.0029 | 20 / 20 |
| wrong head split | 6.22 | 0.0028 | 20 / 20 |
| no final norm | 6.24 | 0.0004 | 20 / 20 |

Exact digits depend on your torch version and hardware. The pattern is the point:

- Every row passes "final loss below 0.05".
- Without the shift, generation exposes the bug: the prompt token matches and nothing after it does.
- With the other three, even generation passes, because one short sequence can be memorized by a wrong model. Only the local probes catch them.

A falling loss means something is learnable, not that the right thing is being learned. Pair it with generation, causality, and held-out evaluation.

# Debugging Order in Practice

If you had no probe harness, the order to work in would be:

1. **Read `__init__` against `forward`.** Anything constructed and never called is free to find.
2. **Test the loss with oracle logits.** No model needed, and it separates objective bugs from model bugs.
3. **Check invariants on pure functions.** Masks, reshapes, rotations all have properties you can assert in one line.
4. **Compare each kernel to a torch primitive.** `scaled_dot_product_attention` is a free oracle.
5. **Check `ln V` at init.** Coarse, but nearly free.
6. **Check causality behaviorally.** Perturb the future, watch the past.
7. **Only then** train anything.
