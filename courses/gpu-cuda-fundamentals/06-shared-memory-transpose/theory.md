# Deeper: Banks, Barriers and Tile Layouts

The main article used the simplest form of each idea: one float per lane, a static `[32][32]` tile, one thread per element, padding as the only fix. Each has a wider version you will meet in real kernels: loads wider than 4 bytes, shared memory sized at launch time, blocks that handle several elements per thread, and a way to avoid conflicts without wasting a column. Every claim here that is not from NVIDIA's documentation was measured on the reference card with `tools/course-figures/gpu_data/measure_06.py`.

## The bank model in full

The rules for compute capability 5.0 and later, which includes this Turing card, from the CUDA C++ Best Practices Guide and Programming Guide:

- **32 banks, each 4 bytes wide.** Successive 32-bit words map to successive banks, and each bank delivers one word per clock.
- **Distinct words in one bank serialize.** A warp request needs as many passes as the largest number of *different* words asked of any one bank. This is `bank_conflict_ways`.
- **The same word never conflicts.** For reads, a word asked for by several lanes is read once and delivered to all of them. The Best Practices Guide calls this a multicast; when every lane asks for the same word it is the broadcast in the lab's table.
- **Writes to the same word do not conflict either**, but only one of the writing lanes succeeds, and which one is undefined. A kernel that lets two lanes store to one shared word must not care which value survives.

**Wider accesses.** A lane can read 8 bytes (`double`, `float2`) or 16 (`float4`) from shared memory in one instruction. A warp then asks for 256 or 512 bytes, and 32 banks of 4 bytes deliver at most 128 bytes per pass, so such a request needs at least 2 or 4 passes however it is arranged. The measurement on the reference card, with the probe of the main article changed to 8-byte loads: consecutive 8-byte elements took 1.97 times as long per request as consecutive floats, which is the same time *per byte*, the minimum; 8-byte elements at a stride of 2 (16 bytes apart) took 3.9 times as long; at a stride of 16 (128 bytes apart, so all in banks 0 and 1) 31.7 times. The practical rule: contiguous wide accesses are as good as contiguous 4-byte ones, and strided wide accesses conflict by the same arithmetic, applied to the 4-byte words they cover.

## A race you can pass by accident

The main article said a missing `__syncthreads()` is a race. It is worth seeing what that means in practice, because it is the class of bug that tests are worst at catching. On the reference card, with the barrier deleted from the tiled kernel, ten runs of each shape gave:

| shape | wrong elements per run |
|---|---|
| $1000 \times 1500$ | about 510,000 of 1,500,000, every run |
| $8192 \times 8192$ | about 21 million of 67 million, every run |
| $64 \times 64$ | 1,093 of 4,096 on the first run, then 0 on the next nine |
| $33 \times 65$ | 666 of 2,145 on the first run, then 0 on the next nine |

The small matrices failed only on the first launch, when their input was not yet in L2 and each warp's global load took hundreds of nanoseconds, long enough for other warps to run ahead and read tile entries that had not yet been written. Once the input was cached, the loads came back fast enough that the race was lost only rarely, never in these nine runs. Nothing about the code changed between the failing and passing runs. A race is a missing guarantee, and whether it shows depends on timing you do not control: a different card, a different load on the GPU, or a different shape can turn a passing test into a failing one. That is why the lab tests large shapes, where the race shows reliably, as well as small ones.

## Barrier rules

`__syncthreads()` does two things. It is an **execution barrier**: no thread of the block continues until all have arrived. And it is a **memory fence** for the block: shared and global memory writes made by any thread before the barrier are visible to every thread of the block after it. Both halves are needed; a barrier that did not also make writes visible would let the tile be complete but not yet readable.

The requirement that every thread reach the same barrier (in the Programming Guide's words, a conditional around it must evaluate "identically across the entire thread block") is the only rule, and it has consequences:

- **No barrier inside a bounds check.** The main article's pitfall, measured: wrong values in every edge tile, no hang.
- **No early `return` before a barrier.** The idiom from module 2, `if (i >= n) return;` as the first line, is correct in a kernel with no barriers and wrong in one with them, because the returning threads never reach the barrier. Guard the memory accesses instead, as the lab's kernels do.
- **Loops are fine if every thread runs the same number of iterations.** A barrier inside `for (k = 0; k < K; ++k)` with the same `K` for the whole block is reached the same number of times by everyone. Module 10's tiled matrix multiply is built on exactly that.

CUDA also provides `__syncthreads_count(p)`, `__syncthreads_and(p)` and `__syncthreads_or(p)`, barriers that also combine a per-thread predicate across the block, and `__syncwarp()` for the 32 lanes of one warp, which module 3's Theory tab described.

## Dynamic shared memory

A `__shared__` array with a size fixed in the source is **static** shared memory. When the size depends on something only known at launch (a tile size chosen by the host, a row length), declare the array without a size, with `extern`, and supply the size in bytes when launching:

```cuda
extern "C" __global__
void transpose_dynamic(const float* in, float* out, int rows, int cols)
{
    extern __shared__ float tile[];          // size given at launch
    // ... index it by hand: tile[i * (TILE + 1) + j] ...
}
```

```python
kernel(grid, (32, 32), (x, out, np.int32(rows), np.int32(cols)),
       shared_mem=32 * 33 * 4)               # bytes, CUDA's third <<<>>> argument
```

A dynamic array is one-dimensional, so the 2D index is written out: row $i$ of a padded tile starts at $i \times 33$. This version of the padded transpose, checked on the reference card, gives exactly the same results as the static one.

A block may use at most 48 KB of shared memory unless the kernel opts in to more. On this card the opt-in allows up to 64 KB. In CUDA C++ the opt-in is `cudaFuncSetAttribute` with `cudaFuncAttributeMaxDynamicSharedMemorySize`; in CuPy it is an attribute of the kernel object. Measured on the reference card, a launch asking for 60 KB of dynamic shared memory failed with `CUDA_ERROR_INVALID_VALUE`, and succeeded after

```python
kernel.max_dynamic_shared_size_bytes = 60 * 1024
```

Module 3's occupancy table is the reason to be careful with it: a block holding 60 KB of the SM's 64 KB leaves room for no second block.

## Swizzling: conflict-free without padding

Padding wastes a column and, more importantly, breaks alignment: a row of 33 floats is 132 bytes, so row $i$ starts at byte $132i$, which is a multiple of 16 only when $i$ is a multiple of 4. Three rows in four can no longer be read with 16-byte `float4` accesses, which must be aligned. High-performance libraries therefore often use a **swizzle** instead: keep the $32 \times 32$ tile, but store element $(i, j)$ in column $j \oplus i$, where $\oplus$ is bitwise exclusive-or.

Before opening it: why is a column read of a swizzled tile conflict-free, and why is a row read still conflict-free?

> **Answer:** Element $(i, j)$ sits at word $32i + (j \oplus i)$, in bank $j \oplus i$ (for $i, j$ from 0 to 31, $j \oplus i$ is also between 0 and 31). For a column read, $j$ is fixed and $i$ runs over the 32 lanes. XOR with a fixed number is a one-to-one map, so the 32 values $j \oplus i$ are all different: 32 banks, one pass. For a row read, $i$ is fixed and $j$ runs over 32 values, and the same argument applies. The lab's graded line `column of a [32][32] tile, XOR-swizzled` is this pattern with $j = 5$, and your function should return 1.

The price is an XOR in every index calculation, which is one integer instruction, and a layout that is harder to read. The idea generalizes, and libraries such as CUTLASS and Triton use swizzled shared-memory layouts for the tiles of their matrix multiplies.

## Block shape: one element per thread, or four

The lab uses $32 \times 32$ blocks, one thread per tile element, because it makes the correspondence between threads and tile entries exact and the index math as simple as it can be. The layout in Mark Harris's widely copied transpose uses $32 \times 8$ blocks instead: each thread handles four elements, looping `for (j = threadIdx.y; j < 32; j += 8)` over the rows of the tile in each phase. Same tile, same padding, a quarter of the threads.

Measured on the reference card, $8192 \times 8192$, same runs:

| kernel | $32 \times 32$ blocks | $32 \times 8$ blocks |
|---|---|---|
| tiled, `[32][32]` | 155–175 GB/s | 220–235 GB/s |
| padded, `[32][33]` | 284–307 GB/s | 255–278 GB/s |

The unpadded kernel does much better with the smaller blocks, and the padded kernel slightly worse. A plausible reason for the first, not isolated here: a 1,024-thread block fills an SM on its own (module 3's thread limit), so while it waits at the barrier nothing else can use the SM, whereas four 256-thread blocks per SM can overlap one block's slow, conflicted phase 2 with another's global loads. The practical lesson is that block shape is a tuning parameter, and the only way to choose it is to measure on the card you care about.

## Two more measurements

**Which side of a naive transpose to leave strided.** The naive kernel in the lab reads coalesced and writes strided. The opposite choice, `threadIdx.x` walking down the rows of `in` so that the writes are coalesced and the reads strided, ran at 188–199 GB/s against 136–150 on the reference card. Both move the same useful bytes and touch the same number of sectors per warp. We did not isolate why strided reads were cheaper here; one plausible factor is that loads can be served from the SM's own L1 cache when a neighbouring warp has just fetched the sector, while stores always travel to L2. If you ever do write a naive transpose, measure both.

**Shape matters beyond the models.** On some shapes the padded kernel was markedly slower than on $8192 \times 8192$: a $7000 \times 9000$ matrix ran at only about 200 GB/s, and $7168 \times 9216$ at about 275, although both are the same size to within 5% and every warp's access pattern is identical in the sector and bank models. Effects like this come from how physical addresses are spread across the DRAM chips and L2 slices, which NVIDIA does not document and these models do not describe. They are one more reason every performance claim in this course is a measurement on a stated shape.
