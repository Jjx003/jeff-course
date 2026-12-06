# Tensor Basics: Shape and Strides

Every deep-learning framework stores a tensor the same way: one flat run of
numbers in memory, plus a little metadata that says how to read that run as a
grid. In this module you build that metadata yourself. Once you can turn an
index like `t[1, 2]` into a position in the flat list, transposes, slices and
broadcasting (module 3) all become small changes to the metadata rather than
copies of the data.

## Your Task

Implement a minimal `Tensor` class that stores:

- `data` — a flat list of numbers in **row-major** (C-contiguous) order: the
  last index changes fastest, so a 2 × 3 matrix is stored row 0 then row 1
- `shape` — a tuple with one size per dimension (axis), e.g. `(3, 4)` for a 3×4 matrix
- `strides` — a tuple with one entry per axis: how many elements of `data` you
  skip when that axis's index increases by one

### Requirements

1. **Constructor** `Tensor(data, shape)` — accept a flat list and a shape tuple.
   Compute strides automatically (C-contiguous order).

2. **`__getitem__(indices)`** — support indexing like `t[1, 2]` using strides.

3. **`numel()`** — return the total number of elements.

4. **`__repr__()`** — return a readable string showing shape and first few values.

### Constraints

- Do **not** use NumPy or any external library.
- Strides are measured in **elements** (not bytes). NumPy reports strides in
  bytes, so a NumPy `float64` array of shape `(2, 3)` shows `(24, 8)` where this
  course writes `(3, 1)`.
- Assume the data list length equals `math.prod(shape)`.

## Examples

```python
t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

print(t.shape)    # (2, 3)
print(t.strides)  # (3, 1)
print(t[0, 0])    # 1
print(t[1, 2])    # 6
print(t.numel())  # 6
```

For a shape `(2, 3)` the strides are `(3, 1)` because:

- Moving one step along axis 0 (rows) skips 3 elements.
- Moving one step along axis 1 (columns) skips 1 element.

The same rule scales to any number of axes. For shape `(2, 3, 4)` one step
along axis 0 skips a whole 3 × 4 block of 12 elements, one step along axis 1
skips a row of 4, and one step along axis 2 moves to the neighbouring element.
The flat offset of an index is the sum of index times stride over all axes:

![A row of 24 numbered cells, offsets 0 to 23, grouped by brackets into two blocks of 12 labelled i0 = 0 and i0 = 1, each split into three groups of 4 labelled i1 = 0, 1, 2. Three arrows hop along the row from offset 0 to 12 (plus 1 times 12), from 12 to 20 (plus 2 times 4) and from 20 to 21 (plus 1 times 1). Cell 21 is filled dark. The line under the row reads offset(1, 2, 1) = 1 x 12 + 2 x 4 + 1 x 1 = 21.](/courses/tensors/01-strides-offset.svg)

> **Key idea:** A tensor is a flat buffer plus `shape` and `strides`. The
> element at index $(i_0, \ldots, i_{k-1})$ lives at offset
> $\sum_j i_j \, s_j$, where $s_j$ is the stride of axis $j$. Everything else in
> this module is bookkeeping around that one sum.
