# Broadcasting

Adding a bias vector to every row of a batch, scaling every channel of an image,
masking every head of an attention matrix: all of these combine tensors of
different shapes. **Broadcasting** is the rule that decides when that is legal
and what the result's shape is, and it does so without copying the smaller
tensor. In this module you implement the rule and an element-wise add built on
it.

## Your Task

Implement `broadcast_add(A, B)` that adds two tensors with broadcasting.

### Broadcasting Rules (NumPy-compatible)

Shapes are compared **right-aligned**. For each dimension pair:

1. If the sizes are equal → keep that size.
2. If one size is `1` → stretch it to match the other.
3. If both are `> 1` and unequal → raise a `ValueError`.
4. Missing leading dimensions are treated as size `1`.

![Left: three rows of boxes aligned on the right. A is (4, 1, 6); B is (5, 6) with a dashed 1 padded in front; out is (4, 5, 6). The 1 in A's middle column and the padded 1 in B's first column are shaded amber as the stretched sizes; captions under the columns read 4 vs 1 stretch B, 1 vs 5 stretch A, 6 = 6 keep. Right: the row 1 2 3 of shape (1, 3) with a dashed copy under it, labelled stride (0, 1), plus the column 10 20 of shape (2, 1) with dashed copies beside it, labelled stride (1, 0), equals the grid 11 12 13 over 21 22 23.](/courses/tensors/03-broadcast-align.svg)

> **Key idea:** Broadcasting never copies. A size-1 axis that is stretched is
> read with a stride of 0, so every step along that axis returns the same
> stored element. The dashed cells in the figure exist only as index
> arithmetic.

### Requirements

1. **`broadcast_shapes(shape_a, shape_b) -> Tuple`**
   Return the output shape after applying broadcasting rules.
   Raise `ValueError` for incompatible shapes.

2. **`broadcast_add(A, B) -> Tensor`**
   Add `A` and `B` element-wise with broadcasting.
   Return a new `Tensor` with the broadcast shape.

### Constraints

- No NumPy.
- Support tensors of any rank, including two inputs of different rank.

## Examples

```python
# Scalar broadcast
a = Tensor([1, 2, 3], (3,))
b = Tensor([10], (1,))
c = broadcast_add(a, b)  # shape (3,): [11, 12, 13]

# Row vector + column vector → matrix
row = Tensor([1, 2, 3], (1, 3))
col = Tensor([10, 20], (2, 1))
out = broadcast_add(row, col)
# shape (2, 3):
# [[11, 12, 13],
#  [21, 22, 23]]

# Shape mismatch
x = Tensor([1, 2, 3], (3,))
y = Tensor([1, 2], (2,))
broadcast_add(x, y)  # raises ValueError
```
