# Solution Walkthrough

## `sectors_touched`

```python
return len({a // sector_bytes for a in addresses})
```

A byte address `a` lies in the aligned piece number `a // sector_bytes`, because pieces start at multiples of `sector_bytes`. The set removes duplicates, which is the coalescing step: lanes that land in the same piece share one fetch, however many of them there are and in whatever order they come. The docstring's promise that no load straddles a boundary is what makes one address per lane enough. Every element in the lab is naturally aligned (a float at a multiple of 4, a `float4` at a multiple of 16), so its bytes cannot cross a 32-byte or 64-byte boundary.

The same line answers every pattern in the table. A few worth checking by hand:

- **Shifted by one float**: addresses $4, 8, \dots, 128$. Pieces $0, 0, \dots, 3, 4$: the last lane, at byte 128, is alone in sector 4. Five.
- **Column of a $1000 \times 1500$ matrix**: addresses $6000\ell$. Consecutive lanes are 6,000 bytes apart, far more than a sector, so 32 distinct sectors, the worst possible.
- **Stride 8 in 64-byte pieces**: addresses $32\ell$, so lanes $2k$ and $2k + 1$ share piece $k$. Sixteen.

## `gather_strided`

```cuda
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) {
    out[i] = in[(i * s) % n];
}
```

Module 2's index and bounds check, with one change in the read. The multiply is done in `int`. The largest product this lab computes is in the timing sweep, $(2^{25} - 1) \times 32 < 2^{30}$, comfortably inside a 32-bit `int`, whose limit is $2^{31} - 1$. Reuse the kernel on an array of 100 million floats at stride 32, though, and `i * s` passes $2^{31}$. Signed overflow is undefined behaviour in C++; in practice the product wraps to a negative number, whose `%` is negative too, and the read lands before the start of `in`. Code meant for arbitrary sizes widens first: `in[(long long)i * s % n]`. (Module 2's Theory tab has the same warning for the global index itself.)

## `add_bias` and `grid_for`

```cuda
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
if (row < rows && col < cols) {
    int k = row * cols + col;
    out[k] = x[k] + bias[col];
}
```

```python
bx, by = BLOCK_2D
return (ceil_div(cols, bx), ceil_div(rows, by))
```

The two pieces have to agree. The kernel says "$x$ walks across columns", so `col` is built from the `.x` components, and the launch must then put enough blocks along $x$ to cover the columns, `ceil_div(cols, 32)`, and enough along $y$ for the rows, `ceil_div(rows, 8)`. Getting one right and the other wrong fails the correctness checks (part of the matrix is never visited). Getting both "wrong" consistently gives correct results at under a third of the speed; only the graded `grid for` lines notice, which is why they are graded.

In the index, `row * cols + col` is the row-major rule: skip `row` whole rows of `cols` elements, then move `col` along. Since `col` is the term multiplied by 1, and `col` comes from `threadIdx.x`, consecutive lanes get consecutive addresses. That one observation is the whole reason this mapping is fast.

The bounds check tests the two coordinates separately, and must. The flattened alternative lets a thread with `col >= cols` through as long as its flat index is inside the matrix, and that index belongs to the next row.

The result is compared with numpy *exactly*. A single float addition is correctly rounded under IEEE 754, on the GPU and in numpy alike, so there is no rounding difference to allow for; a tolerance would only have hidden bugs that produce nearly right values.

## What the reference run shows

On the reference RTX 2070 SUPER, with a plain copy at about 384 GB/s in the same runs: the gather ran at 384, 264, 160 and 87 GB/s at strides 1, 2, 4 and 8, within a few percent of the sector model's 384, 256, 154 and 85, and then at 46 GB/s for every stride from 16 to 32, where the sector model predicts 85 and the fitted 64-byte model 45. `add_bias` ran at about 385 GB/s with your mapping and about 109 GB/s with the provided one, and a copy shifted by one float ran at the same speed as the aligned copy.

## Two experiments worth running

1. **Change the block shape of the slow mapping.** In `launch_add_bias_x_is_row`, and in `BLOCK_2D`, try $(32, 1)$ and $(32, 32)$. With one warp per block there are no neighbouring warps to reuse its sectors, and the reference card dropped to about 70 GB/s. In between it climbs with the number of warps sharing each block's sectors: about 82 GB/s with $32 \times 2$ blocks, 94 with $32 \times 4$, 104–109 with $32 \times 8$, and no further gain at $32 \times 32$. The correct mapping is unaffected by the shape as long as blocks are not tiny: at $32 \times 1$ it too slowed down, to about 217 GB/s, but for a different reason, the one module 3 found for 32-thread SAXPY blocks: at most 16 one-warp blocks fit on an SM, and each does so little work that retiring it and starting the next becomes a noticeable share of the time.
2. **Make the gather's writes strided instead.** Change the kernel to `out[(i * s) % n] = in[i]`, a scatter, and rerun the sweep (the correctness checks will fail, so temporarily change the call in `main` to `timings(True, True)` to force the sweep). Stores are grouped into sectors too. Predict first whether the curve looks the same.
