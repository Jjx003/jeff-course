# Debugging Guide

Every symptom below was produced by running that exact bug against this lab on the reference card.

**`every lane the same word: 32`, `pairs of lanes share a word: 2`, and `lanes l and l + 16 share a word ...: 32`.** Your `bank_conflict_ways` counts requests per bank rather than distinct words. Lanes asking for the same word are served together; reduce the word list to its distinct values first. Every other line is still right, because in those patterns each lane asks for a different word.

**The row of a tile reads 32 and the `[32][32]` column reads 1: every answer looks upside down.** Your function returns how many banks are touched, `len(per_bank)`, rather than the largest number of words in any one bank. Spreading over many banks is the good case; the conflict is set by the busiest bank, not by how many banks are busy.

**The `[32][32]` column reads 1 and the `[32][33]` column reads 32.** The bank is `word % 33` somewhere. There are 32 banks; the 33 belongs to the tile's row length, not the bank count.

**Both `naive transpose is exact` lines are `False`, and the guard line passes.** The store index is the input's, `out[r * cols + c]`, which makes the kernel a copy. The square check fails too, because a copy of a random matrix is not its transpose.

**Only the square check passes for the naive kernel, and the guard line is `False`.** The store uses the input's row length: `out[c * cols + r]` instead of `out[c * rows + r]`. For a square matrix the two are equal, which is why the square check exists alongside the awkward shapes. For $33 \times 65$ the wrong row length throws writes past the end of the output.

**The awkward-shapes line and the guard line are `False` for one kernel, and its square check passes.** A missing bounds check on the store. In the naive kernel that is the only check; in the tiled kernels it is the phase-2 check. A $64 \times 64$ matrix fills whole tiles, so no thread is out of range.

**Only the awkward-shapes line is `False` for the tiled kernel.** Two bugs do this, both confined to the edge tiles. Either the phase-2 bounds check compares the output coordinates with the input's shape (`orow < rows && oc < cols` instead of `orow < cols && oc < rows`), or the `__syncthreads()` sits inside the phase-1 bounds check. The second produced wrong values on about 11,500 of the 1.5 million elements of the $1000 \times 1500$ transpose, all in the tiles along the right and bottom edges, and did not hang.

**Both `tiled transpose is exact` lines are `False` and the guard passes.** Three suspects, all visible on the square matrix. (1) The phase-2 read is `tile[threadIdx.y][threadIdx.x]`, the element this thread loaded itself, so each tile is copied rather than transposed. (2) The output tile uses the block indices unswapped, `oc = blockIdx.x * TILE + ...` and `orow = blockIdx.y * TILE + ...`, so every off-diagonal tile is written to its own position instead of its mirror image. (3) There is no `__syncthreads()` at all. On the reference card the missing barrier failed the square check on its first launch and the awkward shapes on every launch, with about a third of the $1000 \times 1500$ elements wrong. Run the $64 \times 64$ case again and it usually passes, because once the input is cached the race is rarely lost. The Theory tab has the numbers; the point is that a passing small test says nothing about a race.

**`tiled` fails, then *every* later check fails too, with `cudaErrorIllegalAddress` on stderr.** A phase-2 store with the wrong row length, `out[orow * cols + oc]`, wrote far enough past the output to leave mapped memory. That breaks the CUDA context, so the `padded` checks after it fail as well, even if the padded kernel is correct. Only the first error on stderr is real.

**Everything passes, but `transpose_padded` is no faster than `transpose_tiled`.** The padded kernel's tile is still `[TILE][TILE]`. Padding changes speed, never results, so no correctness check can see it; the timing can (on the reference card, about 177 GB/s instead of 290 in the run where this was tried).

**Everything passes, and you removed the phase-1 bounds check.** This bug is real and no check here catches it; we tried. Without the check, threads outside the matrix *read* past the edge of `in`, but the values they load land in tile slots that phase 2 never stores (the phase-2 bounds check rejects exactly those), so the output is right. The reads themselves are out of bounds: in CuPy's memory pool they happen to land in other allocations, but a matrix at the end of a mapping would fault with an illegal address. Guard the load too.

# Habits Worth Keeping

- **Put every barrier at the top level of the kernel.** Bounds checks go around the loads and stores, never around a `__syncthreads()`, and never as an early `return` in a kernel that has one.
- **Draw the tile.** Before writing the phase-2 index, draw a $4 \times 4$ tile and follow one element from `in` through `tile` to `out`. The swapped block indices are much easier to see than to reason out.
- **For every shared-memory access, write down the bank of lanes 0, 1 and 2.** If they are all different and the pattern is regular, it is conflict-free. If any two coincide with different words, count the ways.
- **Test a large shape as well as small ones.** Races and edge-tile bugs show reliably on a $1000 \times 1500$ matrix and only sometimes on a $64 \times 64$ one.

# Further Reading

- Mark Harris, "An Efficient Matrix Transpose in CUDA C/C++" (NVIDIA Technical Blog, 2013): the $32 \times 8$ version of this module, with the same three steps.
- NVIDIA, *CUDA C++ Best Practices Guide*, "Shared Memory" and "Shared Memory and Memory Banks".
- NVIDIA, *CUDA C++ Programming Guide*, the section on `__syncthreads()` under synchronization functions, and the shared-memory section of the compute-capability appendix.
- Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors*, 4th edition (2022), chapter 5 ("Memory architecture and data locality") for tiling with shared memory.
