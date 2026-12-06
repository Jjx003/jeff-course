# Matrix Multiplication

A linear layer, an attention score, a convolution lowered to a GEMM: most of the
arithmetic in a neural network is matrix multiplication. In this module you
write it from scratch on top of the `Tensor` from module 1, and see why the
order of three nested loops can matter as much as the arithmetic inside them.

## Your Task

Implement `matmul(A, B)` that multiplies two 2-D `Tensor` objects.

### Requirements

1. **`matmul(A, B) -> Tensor`**
   - `A` has shape `(m, k)`, `B` has shape `(k, n)`.
   - Return a new `Tensor` with shape `(m, n)`.
   - Raise a `ValueError` if the inner dimensions don't match.

2. **Naive triple loop** first — correctness over speed.

3. **Optional bonus**: implement a cache-friendly version by reordering loops
   to improve L1 cache utilisation.

### Constraints

- Build on top of your `Tensor` from problem 1.
- Do **not** use NumPy or any BLAS library (BLAS, the Basic Linear Algebra
  Subprograms, is the standard optimised library interface for this operation).

## Examples

```python
A = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
B = Tensor([7, 8, 9, 10, 11, 12], (3, 2))

C = matmul(A, B)
# C.shape == (2, 2)
# C[0,0] = 1*7 + 2*9  + 3*11 = 58
# C[0,1] = 1*8 + 2*10 + 3*12 = 64
# C[1,0] = 4*7 + 5*9  + 6*11 = 139
# C[1,1] = 4*8 + 5*10 + 6*12 = 154
print(C[0, 0])  # 58
print(C[1, 1])  # 154
```

Each output element pairs one row of `A` with one column of `B`. Drawing `B`
above the result makes that pairing visible:

![Matrix A, 2 by 3, at the left with its second row 4 5 6 outlined. Matrix B, 3 by 2, above the result with its first column 7 9 11 outlined. The result C, 2 by 2, holds 58 64 over 139 154, with 139 filled dark at the crossing of the outlined row and column. Text at the right: C(1, 0) = 4 x 7 + 5 x 9 + 6 x 11 = 28 + 45 + 66 = 139; shapes (2, 3) @ (3, 2), the inner 3 is summed out and the outer 2 and 2 remain; work 2 x 2 outputs x 3 terms = 12 multiply-adds.](/courses/tensors/02-matmul-shapes.svg)

> **Key idea:** Shapes compose as $(m, k) \times (k, n) \to (m, n)$: the shared
> inner size $k$ is summed away and the outer sizes survive. Check this before
> you write a single loop; a shape mismatch is the most common matmul bug.

## Performance Note

How much arithmetic does the triple loop do? There are $m n$ outputs, and each
is a dot product of length $k$: $k$ multiplies and $k$ adds (counting the add
into a zero accumulator). That is $2mnk$ floating-point operations (FLOPs), and
for square matrices of size $n$:

$$\text{FLOPs} = 2n^3$$

For `n = 1024`, that's about 2.1 billion FLOPs. An optimised BLAS routine on a
modern CPU finishes it in tens of milliseconds by using SIMD instructions,
several cores and cache blocking; a pure-Python triple loop takes minutes.
