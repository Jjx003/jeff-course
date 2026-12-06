# Theory: What is a Tensor?

A **tensor** is a multi-dimensional array of numbers. Its **rank** is the
number of indices you need to pick out one element, which is also the length
of its shape. Tensors generalise the objects you already know:

| Name     | Rank | Shape example |
|----------|------|---------------|
| Scalar   | 0    | `()`          |
| Vector   | 1    | `(n,)`        |
| Matrix   | 2    | `(m, n)`      |
| 3-tensor | 3    | `(b, m, n)`   |

In deep learning, a "batch of images" is a 4-D tensor with shape `(batch, channels, height, width)`.

---

## Memory Layout

Memory is one-dimensional: a list of addresses. So a tensor's data lives in a
**flat, contiguous block of memory**, and the *shape* and *strides* tell us how
to interpret that flat array as a multi-dimensional structure.

### Strides

For a tensor with shape $(d_0, d_1, \ldots, d_{k-1})$ (so $d_j$ is the size of
axis $j$), the **C-contiguous strides** are:

$$s_i = \prod_{j=i+1}^{k-1} d_j$$

with the empty product for the last axis equal to 1. For example, shape
$(2, 3, 4)$ gives strides $(12, 4, 1)$.

To access the element at index $(i_0, i_1, \ldots, i_{k-1})$, compute the flat offset:

$$\text{offset} = \sum_{j=0}^{k-1} i_j \cdot s_j$$

Why is the stride of axis $i$ the product of all the sizes *after* it? Try to
answer before opening the box.

> **Derivation (C-contiguous strides):** In row-major order the last index
> changes fastest. Fix every index except $i_{k-1}$: consecutive values of
> $i_{k-1}$ sit next to each other, so $s_{k-1} = 1$.
>
> Now increase $i_{k-2}$ by one. Before you reach the next value of $i_{k-2}$
> you must step through every value of $i_{k-1}$, which is $d_{k-1}$ elements,
> so $s_{k-2} = d_{k-1}$.
>
> In general, one step along axis $i$ skips one complete sub-block made of all
> later axes. That sub-block holds $d_{i+1} \times \cdots \times d_{k-1}$
> elements, so $s_i = \prod_{j>i} d_j$, which is the same as the recurrence
> $s_i = s_{i+1} \, d_{i+1}$ the tips page uses. For shape $(2, 3, 4)$:
> $s_2 = 1$, $s_1 = 4$, $s_0 = 3 \times 4 = 12$.

### Why Strides Matter

Strides make **zero-copy views** possible. A transpose, a slice, or (sometimes) a
reshape can return a new tensor that shares the same underlying data but has
different shape and strides, so no memory is copied. This is how NumPy and
PyTorch make these operations cheap.

```
data = [1, 2, 3, 4, 5, 6]

shape=(2,3), strides=(3,1)   →  [[1, 2, 3],
                                  [4, 5, 6]]

shape=(3,2), strides=(2,1)   →  [[1, 2],    (reshape, same data)
                                  [3, 4],
                                  [5, 6]]

Transposed: shape=(2,3)→(3,2), strides=(3,1)→(1,3)
```

The transpose is the interesting one, because it reads the same six numbers in
a different order:

![Left, a 2 by 3 grid holding 1 2 3 over 4 5 6, labelled view A, strides (3, 1). Right, a 3 by 2 grid holding 1 4, 2 5, 3 6, labelled view A.T, strides (1, 3). In the middle, the single buffer 1 to 6 with offsets 0 to 5; arrows from both grids point at it. Each number has the same shade in all three places, showing both views read one buffer.](/courses/tensors/01-transpose-view.svg)

> **Pitfall:** A transposed view is **not contiguous**: its strides `(1, 3)`
> are not the C-contiguous strides `(2, 1)` of its shape `(3, 2)`. Code that
> assumes "the data list is already in row-major order for this shape", such as
> a reshape that only rewrites the shape, gives wrong answers on such a view.
> NumPy and PyTorch handle this by copying when needed: `reshape` may copy, and
> PyTorch's `view` refuses to run on a layout it cannot express.

---

## C-order vs F-order

- **C-order (row-major)**: last axis varies fastest. Default for NumPy, PyTorch.
- **F-order (column-major)**: first axis varies fastest. Default for MATLAB, Fortran.

For shape $(2, 3)$ the F-order strides are $(1, 2)$, the mirror image of the
C-order rule. This course uses C-order throughout.
