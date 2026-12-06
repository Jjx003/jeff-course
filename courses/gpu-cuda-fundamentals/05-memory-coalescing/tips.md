# Debugging Guide

Every symptom below was produced by running that exact bug against this lab on the reference card.

**The sector lines read `1 sectors, 128 of 32 bytes used (400%)`, `2 sectors` for stride 2, and so on.** Your `sectors_touched` divides by 128 instead of `sector_bytes`, so it counts cache lines. Every count is a quarter of the right one, and an efficiency above 100% is the giveaway: 128 useful bytes cannot fit in 32 fetched ones.

**Every sector line says `32 sectors`, including the broadcast and the contiguous run.** You counted addresses rather than distinct sectors, for example with a list instead of a set. Lanes whose addresses fall in the same sector share one fetch; that sharing is the entire point of coalescing.

**Most lines are right, but `float, stride 32` says 125, the shifted run says 4, and the matrix column says 5813.** Your count is the span from the lowest to the highest address divided by the sector size, which assumes every sector in between is touched. That is true for strides up to 8 and false once lanes are more than a sector apart, and it misses the fifth sector of a misaligned run. Count the sectors the addresses actually fall in.

**`strided gather writes nothing past n: False`, and both `matches numpy` lines pass.** The gather has no bounds check. The launch covers 1,024 threads for 1,000 elements, and the last 24 wrote into the guard region. As in module 2, nothing crashes.

**Both `strided gather matches numpy` lines are `False`, nothing on stderr.** Two bugs produce exactly this: a scatter instead of a gather (`out[(i * s) % n] = in[i]`, which applies the inverse permutation), or a missing `% n` (`in[i * s]`, which reads past the end of `in` for large `i`; in CuPy's memory pool those reads land in other allocations and do not fault, so the values are silently wrong).

**Only `strided gather matches numpy (n=1000003 ...)` is `False`.** The index ignores the block, `int i = threadIdx.x;`. With $n = 5$ a single block covers everything, so the small check passes; with a million elements, every block writes over the first 256.

**All four `add_bias` checks are `False`, including the guard.** The kernel checks `row < rows` but not `col < cols`. The threads past the right edge of each row write into the start of the next row (with a bias value read from past the end of `bias`), and on the last row they write past the end of the matrix.

**Only `add_bias writes nothing outside the matrix (33 x 65): False`.** The kernel checks `col < cols` but not `row < rows`. The $33 \times 65$ launch covers 40 rows, and rows 33 to 39 land in the guard region. The $1000 \times 1500$ check cannot see it, because 1000 rows is exactly 125 blocks of 8 and there is no overhang at the bottom.

**The three `add_bias matches numpy` lines are `False` and the guard line passes.** Several bugs give this, all inside the matrix: a flattened bounds check (`row * cols + col < rows * cols`, which lets threads past the right edge write into the next row, the pitfall in the main article); the wrong row length in the index (`row * rows + col`); the index of a column-major matrix (`col * rows + row`); or `bias[row]` instead of `bias[col]`. Print the first mismatching `(row, col)` in `check_add_bias` if you cannot tell which.

**`grid for 1000 x 1500 ...: (32, 188)` and `(2, 9)` for $33 \times 65$, with the first two `add_bias` checks `False`.** `grid_for` has its dimensions swapped: it sizes $x$ by the rows and $y$ by the columns, so the grid misses columns 1024 to 1499. The $7 \times 3$ check still passes, because both ways round round up to a single block.

**`grid for 1 x 1 ...: (0, 0)`, `(46, 125)` for $1000 \times 1500$.** `grid_for` uses floor division. The $7 \times 3$ check passes anyway, for the reason module 2's tips gave: asked to launch a zero-sized grid, CuPy launches one block.

**Every check passes, but the `grid for` lines read `(32, 188)` and `(2, 9)`, and your `add_bias` runs at about 109 GB/s.** You wrote the slow mapping consistently: `threadIdx.x` walks down rows in the kernel *and* `grid_for` sizes $x$ by the rows. The results are right, which is why only the graded grid lines catch it; the timing is the provided slow kernel's. Swap both.

**Everything after some point is `False`, with `cudaErrorIllegalAddress` on stderr.** A kernel wrote far enough out of bounds to leave mapped memory, which breaks the CUDA context for every later call. Only the first error on stderr is real; fix the kernel it names.

# Habits Worth Keeping

- **Name your indices `row` and `col`, not `i` and `j`.** Then the rule is easy to check by eye: `col` comes from the `.x` components, and `col` is the index that is multiplied by 1.
- **Ask "what do the 32 lanes of one warp touch?"** For any load, write down the addresses of lanes 0, 1 and 2. If they are 4 bytes apart, the load is coalesced. If they are a row apart, it is not.
- **Test shapes that overhang in each direction separately.** A matrix that fits the block exactly in one dimension hides a missing bounds check in that dimension.
- **Compare with a copy timed in the same run.** Absolute bandwidth drifted by 15% between sessions on the reference card; ratios did not.

# Further Reading

- NVIDIA, *CUDA C++ Best Practices Guide*, "Coalesced Access to Global Memory": the sector rule, the misaligned and strided examples, and the 256-byte alignment guarantee.
- NVIDIA, *Nsight Compute Kernel Profiling Guide*, "Memory" terminology: the definitions of sector and cache line, and the metrics that count sectors per request, which is this lab's `sectors_touched` measured on real kernels.
- Mark Harris, "How to Access Global Memory Efficiently in CUDA C/C++ Kernels" (NVIDIA Technical Blog, 2013): the offset and stride experiments on older hardware. Newer cards are more forgiving of misalignment and just as unforgiving of stride.
