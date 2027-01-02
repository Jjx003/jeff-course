# Theory: Matrix Multiplication

## Definition

Given $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$, the product
$C = AB \in \mathbb{R}^{m \times n}$ is defined element-wise as:

$$C_{ij} = \sum_{l=0}^{k-1} A_{il} \cdot B_{lj}$$

Each output element $C_{ij}$ is an **inner product** between row $i$ of $A$ and column $j$ of $B$.

---

## The Naive Algorithm

```python
for i in range(m):
    for j in range(n):
        acc = 0
        for l in range(k):
            acc += A[i, l] * B[l, j]
        C[i, j] = acc
```

Complexity: $O(mnk)$. For square matrices: $O(n^3)$.

---

## Cache Behaviour

Modern CPUs can do arithmetic far faster than main memory can feed them, so
**memory latency** is usually the bottleneck. The CPU does not fetch single
numbers: it fetches a whole **cache line** (64 bytes on typical x86 CPUs, so
eight `float64` values) and keeps it in a small fast cache. Code
that uses all eight values of a line before moving on is cheap; code that uses
one value per line pays a fetch for every element.

The naive ijk loop accesses `B` column-by-column, which is **cache-unfriendly**
for row-major storage:

```
B accessed as: B[0,j], B[1,j], B[2,j] ...
               ↑ these are stride-n apart in memory → cache misses
```

### ikj Loop Order (cache-friendly)

Reordering to **ikj** keeps the inner loop accessing consecutive elements of `B`:

```python
for i in range(m):
    for l in range(k):       # ← moved k-loop outward
        for j in range(n):   # ← B[l, j] is now contiguous!
            C[i,j] += A[i,l] * B[l,j]
```

The inner loop now streams through a full row of `B`, maximising cache line usage.
The picture shows which offsets of a 4 × 4 `B` each innermost loop reads:

![A 4 by 4 matrix B drawn as one row of 16 offsets, grouped into rows 0 to 3. Top strip, ijk order: the reads land on offsets 1, 5, 9 and 13, one per row, joined by long arcs and labelled stride n = 4. Bottom strip, ikj order: the reads land on offsets 4, 5, 6 and 7, four neighbours in row 1, labelled stride 1.](/courses/tensors/02-loop-order.svg)

Both orders do exactly the same $2mnk$ FLOPs and produce the same `C`; only
the order of memory accesses changes. In compiled code that is worth a lot: on
one test machine a C++ version (`g++ -O2`, $n = 1024$, `double`) ran in about
1.0 s with ijk and 0.45 s with ikj.

> **Pitfall:** Do not expect the same win in pure Python. Each `A[i, l]` in
> Python is a method call, an index computation and a boxed float, which costs
> far more than a cache miss, so the access order is drowned out. Timing the two
> orders with the course's `Tensor` class at $n = 160$ gave about 1.0 s for ijk
> and 1.5 s for ikj: ikj was *slower*, because its inner loop also reads and
> writes `C[i, j]` on every step. Loop order is a lesson for compiled code and
> NumPy kernels, not for interpreted loops.

---

## Block / Tiled MatMul

For large matrices, even ikj misses because `C` and `A` rows don't fit in L1 cache.
**Tiling** splits matrices into small blocks that each fit in cache:

$$C_{IJ} = \sum_{L} A_{IL} \cdot B_{LJ}$$

where $I, J, L$ are block indices. This is the foundation of BLAS `dgemm`.

---

## Why This Matters

Every layer in a neural network is ultimately a matrix multiplication:

- Linear layer: $Y = XW^T$
- Attention: $\text{softmax}(QK^T/\sqrt{d_k}) \cdot V$

GPUs achieve TeraFLOP/s of matmul throughput using thousands of cores and
hardware-accelerated tensor cores.
