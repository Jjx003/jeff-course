# Theory: Broadcasting

## Motivation

Without broadcasting, adding a bias vector to every row of a matrix would
require explicit loops or memory duplication. Broadcasting makes this implicit
and zero-copy.

```python
# Without broadcasting (manual loop):
for i in range(m):
    for j in range(n):
        C[i, j] = A[i, j] + b[j]

# With broadcasting (conceptual):
C = A + b   # b has shape (n,) → treated as (1, n) → broadcast to (m, n)
```

---

## The Rules

Align shapes from the **right**:

```
A:     (4, 1, 6)
B:        (5, 6)
─────────────────
out:   (4, 5, 6)
```

Step by step:
- Dim -1: `6 == 6` → `6`
- Dim -2: `1` vs `5` → `5` (A is stretched)
- Dim -3: `4` vs missing (treated as `1`) → `4` (B is stretched)

---

## Implementation Strategy

### Option A: Index arithmetic (zero-copy simulation)

For each output index $(i_0, \ldots, i_{k-1})$, compute the corresponding
index into `A` and `B` by **clamping** each index to `min(idx, size-1)`:

$$a_{\text{idx}} = \min(i_j,\; \text{shape}_A[j] - 1)$$

This simulates "repeating" the size-1 dimension without allocating extra memory.

### Option B: Stride tricks

Set stride to `0` for any broadcast dimension. Then the flat offset computation
naturally repeats the same element:

$$\text{offset} = \sum_j i_j \cdot s_j \quad \text{where } s_j = 0 \text{ if dim}_j = 1$$

This is exactly how NumPy implements broadcasting internally (you can see it with
`np.broadcast_to(np.arange(3.0), (2, 3)).strides`, which is `(0, 8)` in bytes).

Options A and B look different but read exactly the same elements. Why?

> **Derivation (clamping is a zero stride):** Take one axis $j$ of the padded
> input shape, of size $d_j$, while the output has size $n_j$ on that axis.
> Broadcasting is only legal if $d_j = n_j$ or $d_j = 1$.
>
> *If $d_j = n_j$*, then the output index satisfies $i_j \le n_j - 1 = d_j - 1$,
> so $\min(i_j, d_j - 1) = i_j$: clamping changes nothing, and the term
> $i_j s_j$ uses the input's real stride.
>
> *If $d_j = 1$*, then $\min(i_j, 0) = 0$ for every $i_j$, so the term
> contributes $0 \cdot s_j = 0$. Setting the stride to 0 gives $i_j \cdot 0 = 0$
> as well.
>
> In both cases the axis contributes the same amount to the offset, so the two
> options compute identical offsets for every output index.

> **Pitfall:** Pad the shapes to compare them, but index each input with its
> **own** rank. If `A` has shape `(3,)` and the output is `(2, 3)`, the padded
> index for `A` is `(i, j)`; `A` itself must be indexed with `(j,)`. Passing the
> padded tuple to a `zip(indices, strides)` offset silently drops the *last*
> index instead of the first, and `(3,) + (2, 1)` comes out as
> `[11, 11, 11, 21, 21, 21]` instead of `[11, 12, 13, 21, 22, 23]`.

---

## Why Broadcasting Matters for Deep Learning

Broadcasting is pervasive in neural networks:

| Operation          | Broadcasting pattern |
|--------------------|----------------------|
| Add bias           | `(batch, n) + (n,)` |
| Layer norm scale   | `(batch, seq, d) * (d,)` |
| Attention mask     | `(batch, heads, seq, seq) + (1, 1, seq, seq)` |

Understanding broadcasting is essential for reading and debugging tensor code.
