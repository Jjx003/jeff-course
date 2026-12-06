# Memory Coalescing

In module 2, SAXPY ran as fast as a plain copy, and nothing in the kernel was clever: thread `i` touched element `i`. That turns out to be the whole trick. Change one index expression so that neighbouring threads touch floats a few elements apart, and the same kernel, moving the same number of useful bytes, runs eight times slower. No arithmetic changed and no extra data was read by the program. The memory system simply fetched bytes nobody asked for.

This module explains why. The key is the unit in which memory is delivered to the SMs and the way a warp's 32 loads are combined into requests. You will count those units by hand, then in code, then watch a bandwidth sweep follow your count. Then you will apply the rule to the most common layout in deep learning, a row-major matrix, and see what happens when a 2D grid is laid over it the wrong way round.

## Memory comes in sectors

Global memory is not delivered one float at a time. The unit of transfer between DRAM, the L2 cache and the SMs' L1 caches is the **sector**: an aligned, 32-byte piece of memory, meaning the bytes from address $32k$ to $32k + 31$ for some integer $k$. Caches organize sectors in groups of four, a 128-byte **cache line**, but the line is only bookkeeping: a cache fetches and tracks individual sectors. (Both definitions are from NVIDIA's Nsight Compute documentation.)

A load instruction is executed by a whole warp at once, and each of its 32 lanes (a lane is a thread's position, 0 to 31, within its warp, from module 3) supplies its own address. The hardware looks at all 32 addresses together and requests every sector that at least one of them falls in, **once**. In the words of NVIDIA's *CUDA C++ Best Practices Guide*, the warp's accesses "coalesce into a number of transactions equal to the number of 32-byte transactions necessary to service all of the threads of the warp." That merging is called **coalescing**, and a warp whose loads merge into the fewest possible sectors has **coalesced** access.

So the cost of a warp's load is the number of distinct sectors its addresses touch, and the fraction of the fetched bytes that the program actually wanted is its **efficiency**:

$$
\text{efficiency} = \frac{\text{bytes the lanes asked for}}{32 \times \text{sectors touched}}.
$$

![Three rows, each showing the 32 lanes of one warp above a strip of memory divided into 32-byte sectors. Top, contiguous floats: lane l reads bytes 4l to 4l plus 3, the 32 reads fill 4 adjacent sectors completely, efficiency 100 percent. Middle, stride 2: lanes read every other float, the reads span 8 sectors and use half of each, efficiency 50 percent. Bottom, stride 8, wrapped onto two lines of 16 sectors: each lane's float lies in its own sector, 32 sectors are fetched and one eighth of each is used, efficiency 12.5 percent.](/courses/gpu-cuda-fundamentals/05-warp-sectors.svg)

With 4-byte floats, one warp asks for $32 \times 4 = 128$ bytes. If lane $\ell$ reads the float at byte offset $4\ell$ from an aligned start, those 128 bytes are exactly four sectors, and efficiency is 100%. Now spread the lanes out.

Before opening it: if lane $\ell$ reads the float at index $s\ell$ (a **stride** of $s$ floats), how many sectors does the warp touch, as a function of $s$?

> **Derivation (sectors at stride $s$):** Lane $\ell$ reads bytes $4s\ell$ to $4s\ell + 3$. Consecutive lanes are $4s$ bytes apart.
>
> *If $s \le 8$*, then $4s \le 32$: consecutive lanes are at most one sector apart, so no sector between the first lane and the last is skipped. The reads cover the region from byte 0 to byte $4s \cdot 31 + 3$, which lies inside the first $4s$ sectors ($128s$ bytes) and reaches into the last of them. So the warp touches $4s$ sectors.
>
> *If $s \ge 8$*, then $4s \ge 32$: consecutive lanes are at least a sector apart, so no two lanes share a sector, and the warp touches 32 sectors, one per lane.
>
> The two cases agree at $s = 8$ (32 sectors). The efficiency is $128 / (32 \cdot 4s) = 1/s$ for $s \le 8$, and $128 / (32 \cdot 32) = 1/8$ from there on: a stride of 2 wastes half the bandwidth, and anything from 8 up wastes seven-eighths of it.

Three more cases complete the rule, and each is one of the graded lines in the lab:

- **Order within the warp does not matter.** If the 32 lanes read the same 32 consecutive floats in a scrambled order, the set of sectors is the same four, and so is the cost.
- **Every lane reading the same address** costs one sector. The value is delivered to all 32 lanes, a *broadcast*.
- **Misalignment costs a sector.** If the 32 consecutive floats start 4 bytes past a sector boundary, the last float spills into a fifth sector: 5 sectors for 128 bytes, 80% efficiency. The Best Practices Guide gives the same count ("five 32-byte segments will be requested"). CUDA's allocator returns addresses aligned to at least 256 bytes, so an array's first element always starts a sector; misalignment comes from offsets such as `in[i + 1]`, or slices such as `x[1:]`.

> **Key idea:** Coalescing is a rule about the 32 lanes of one warp at one instruction: **consecutive lanes should touch consecutive addresses.** Then a warp's 128 bytes arrive in 4 sectors. Anything that pulls the lanes apart multiplies the sectors fetched, and the bus spends its time carrying bytes nobody reads.

## Predicting a bandwidth sweep

The lab's first kernel is a **strided gather**:

```cuda
out[i] = in[(i * s) % n];
```

Thread `i` writes `out[i]`, so the writes are contiguous whatever `s` is. Its read, though, is `s` floats away from its neighbour's: warp by warp, the reads are exactly the stride-$s$ pattern above. (The `% n` wraps the index back into the array. Wrapped reads revisit sectors that were first fetched tens of megabytes of traffic earlier, long since evicted from the 4 MB L2, so they get no help from the cache.)

To turn sector counts into a bandwidth prediction, measure what the card can move and charge each kernel for what it moves. A plain copy reads 4 bytes and writes 4 bytes per element, all useful, so a copy's rate is the rate at which DRAM moves bytes. The gather also writes 4 bytes per element, but each element's read costs its share of the warp's sectors: $32 \times (\text{sectors})$ bytes shared among 32 elements, which is exactly (sectors) bytes per element.

Before opening it: what fraction of copy speed should the gather reach at $s = 2$ and at $s = 8$, counting **useful** bandwidth (the 8 bytes per element the program asked for)?

> **Derivation (the sector model):** At the copy's byte rate, the time per element is proportional to the bytes moved, $4 + \text{sectors}$. Useful bandwidth is therefore
>
> $$ \text{useful GB/s} \approx \text{copy GB/s} \times \frac{8}{4 + \text{sectors}}. $$
>
> At $s = 1$: $8/(4 + 4) = 1$, copy speed. At $s = 2$: 8 sectors, $8/12 = 2/3$. At $s = 8$: 32 sectors, $8/36 \approx 0.22$. For every $s \ge 8$ the count stays at 32, so the model predicts a floor at about 22% of copy speed.

The lab runs this sweep for $s = 1$ to $32$ and prints the model's prediction next to each measurement, computed with *your* `sectors_touched`. The results are at the end of this page. Commit to your prediction first.

## Two dimensions: which thread gets which element

Most tensors in deep learning are **row-major** matrices: the elements of a row are consecutive in memory, and element $(r, c)$ of a matrix with `cols` columns lives at index $r \cdot \texttt{cols} + c$. Walking along a row is stride 1; walking down a column is stride `cols`.

A kernel over a matrix is naturally launched as a 2D grid of 2D blocks, with two copies of module 2's index formula, one per dimension. Module 2's Theory tab showed the pattern and module 3 showed how a 2D block is cut into warps: its threads are ordered with `threadIdx.x` varying fastest, and each run of 32 in that order is a warp. For this lab's blocks of $32 \times 8$ threads, that means **a warp is one row of the block**: fixed `threadIdx.y`, and `threadIdx.x` from 0 to 31.

So the choice that decides coalescing is which of `threadIdx.x` and `threadIdx.y` walks along the matrix's rows:

- **`threadIdx.x` → column.** The 32 lanes of a warp take 32 consecutive columns of one row: 128 consecutive bytes, 4 sectors.
- **`threadIdx.x` → row.** The 32 lanes take 32 consecutive rows of one column. Their addresses are `cols` × 4 bytes apart, a stride of `cols` floats: for any matrix wider than 7 columns, 32 sectors.

The two kernels compute the same thing, and both are correct. The lab's example is adding a per-column bias to a row-major matrix, the operation at the end of every linear layer:

```cuda
out[row * cols + col] = x[row * cols + col] + bias[col];
```

You write it with `threadIdx.x` → column. The harness also runs a provided version with `threadIdx.x` → row, so you can see the cost.

With `threadIdx.x` covering columns, the grid's $x$ dimension must cover the columns and its $y$ dimension the rows, each rounded up. Try it for a $1000 \times 1500$ matrix (1000 rows, 1500 columns) with $32 \times 8$ blocks: how many blocks along $x$ and along $y$, and how many threads of the grid have nothing to do?

> **Answer:** Along $x$, $\lceil 1500 / 32 \rceil = 47$ blocks, covering $47 \times 32 = 1504$ columns. Along $y$, $\lceil 1000 / 8 \rceil = 125$ blocks, exactly 1000 rows. The grid is $(47, 125)$ with $1504 \times 1000$ threads, of which the 4 columns of overhang, 4,000 threads, fail the bounds check. A $33 \times 65$ matrix overhangs in both directions: $(\lceil 65/32 \rceil, \lceil 33/8 \rceil) = (3, 5)$, covering $96 \times 40$ positions for 2,145 elements.

> **Pitfall:** In 2D, a bounds check must test **both** coordinates: `if (row < rows && col < cols)`. A single check on the flattened index, `row * cols + col < rows * cols`, looks equivalent but is not. A thread past the right edge of row $r$ has a flat index inside row $r + 1$, passes that check, and writes a wrong value into the next row.

## What to implement

Four TODOs, in the `SRC` string and the Python below it. A good order is 3, 1, 4, 2:

1. **`gather_strided` kernel**: global index, bounds check, `out[i] = in[(i * s) % n]`.
2. **`add_bias` kernel**: column from the $x$ components, row from the $y$ components, both bounds checked, then `out = x + bias` for that element.
3. **`sectors_touched(addresses, sector_bytes=32)`**: the number of distinct `sector_bytes`-aligned pieces that the given byte addresses fall in. The harness uses it for a table of access patterns and for the model column of the sweep. (The `sector_bytes` argument lets the harness count in 64-byte pieces too; the reason is at the end of this page.)
4. **`grid_for(rows, cols)`**: the `(blocks along x, blocks along y)` launch for `add_bias`, with `BLOCK_2D = (32, 8)` threads per block and $x$ running across columns.

The starter runs as it is and prints `False` or "not implemented" for everything, and skips the timings of any kernel whose checks have not passed.

**What the checks pin.** The first block of stdout is your `sectors_touched` on twelve warp access patterns, each printed with the useful bytes and efficiency the harness derives from your count: contiguous and strided floats, a misaligned run, a broadcast, a scrambled order, contiguous `double` and `float4` loads (8 and 16 bytes per lane), one field of an array of 16-byte structs, and a column of a row-major matrix. Three more lines count in 64-byte pieces, and three lines print `grid_for` for $1000 \times 1500$, $33 \times 65$ and $1 \times 1$. The gather must match numpy exactly (it only moves values) for $n = 1{,}000{,}003$ at strides 1, 2, 7 and 32, and for $n = 5$, fewer elements than one warp, and must write nothing into a guard region past `n`. `add_bias` must match numpy exactly on $1000 \times 1500$ (overhang on the right only), $33 \times 65$ (overhang on both sides) and $7 \times 3$ (smaller than one block), with every output initialized to NaN so that an element nobody writes is caught; and a guard region after a $33 \times 65$ output must stay untouched.

## Timing it: predict first

Once the checks pass, stderr shows three experiments on 32-million-float arrays (128 MB each) and an $8192 \times 8192$ matrix (256 MB). Predict each before you look:

1. The gather at strides 2, 4, 8, 16 and 32, as a fraction of the plain copy.
2. `add_bias` with the two mappings: how many times slower is `threadIdx.x` → row?
3. A contiguous copy whose reads are shifted by one float: how much slower than the aligned one?

Here is what the reference RTX 2070 SUPER printed. A plain copy on this card measures anywhere from about 340 to 390 GB/s depending on the session (module 1's Theory tab); in every run behind this page it reached about 385 GB/s. That is exactly why every number below is compared with a copy timed in the same run.

**The sweep follows the sector count, then falls below it.** The Lab tab draws the measured curve and your model's curve side by side as the sweep runs.

![Useful bandwidth of the strided gather against stride from 1 to 32 on the reference RTX 2070 SUPER, median of five sweeps. The measured curve starts at 384 GB/s at stride 1, falls to 264 at stride 2, 160 at stride 4 and 87 at stride 8, keeps falling to 46 at stride 16 and stays flat at 46 out to stride 32. The sector model's curve lies on the measurement up to stride 8 and then stays flat at about 85, well above it. A dashed third curve, the same model with 64-byte pieces, coincides with the sector model up to stride 8 and then follows the measurement down to 46.](/courses/gpu-cuda-fundamentals/05-stride-sweep.svg)

| stride | measured (GB/s) | sector model | 64-byte model |
|---|---|---|---|
| 1 | 384 | 384 | 384 |
| 2 | 264 | 256 | 256 |
| 4 | 160 | 154 | 154 |
| 8 | 87 | 85 | 85 |
| 16 | 46 | 85 | 45 |
| 32 | 46 | 85 | 45 |

Up to stride 8, the sector count predicts the measurement to within a few percent. Beyond it, the model says the bandwidth should stay at 85 GB/s, since every lane already has its own sector, but the measurement keeps falling, to 46 GB/s at stride 16, and stays there. Something is fetching more than one sector per lane.

The simplest explanation that fits is that the memory system moves data between DRAM and L2 in 64-byte pieces, two sectors at a time, even though the SMs ask in 32-byte sectors. Count in 64-byte pieces and the bytes per element become $4 + 2 \times (\text{pieces})$; that model is the third column, and it matches every measured stride from 9 to 32 to within about 1 GB/s. NVIDIA does not document a 64-byte DRAM access size for this card, so treat it as a fitted explanation, not a specification. It changes nothing about the practical rule: the SMs ask in sectors, and whatever the memory below them does with a scattered request, scattering costs you.

**The 2D mapping costs 3.5×.** With `threadIdx.x` → column, `add_bias` ran at about 385 GB/s, copy speed. With `threadIdx.x` → row it ran at about 109 GB/s. That is bad, but not as bad as the stride-32 gather's 46, although each warp touches 32 sectors in both. The difference is the other warps of the block: in a $32 \times 8$ block, the warps with `threadIdx.y` = 0 to 7 read eight neighbouring columns of the same 32 rows, which are the other floats of the very same sectors, moments apart, and some of those reads find their sector still in cache. Take the neighbours away and the benefit goes: with $32 \times 1$ blocks, one warp per block, the wrong mapping fell to about 70 GB/s on the reference card. Caches recover part of the waste, never all of it.

**Misalignment by one float cost nothing measurable.** The shifted copy ran at the same 384 GB/s as the aligned one, in every run. Each warp's shifted read does touch 5 sectors instead of 4, but the fifth is the first sector of the next warp's read, so the extra request is for data that is fetched anyway, and on this card the caches absorb it. The sector count is still right; it counts *requests*, and a request for a sector that is already in cache costs far less than a trip to DRAM.
