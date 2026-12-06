# Deeper: Sectors, Caches, Alignment and Data Layout

The main article reduced global-memory performance to one count, sectors per warp request. This page fills in what sits around that count: which caches the sectors pass through, where alignment comes from and where it goes wrong, how wider loads change the picture, and the data-layout decision the sector count settles most often in practice, arrays of structures against structures of arrays.

## The path of a load

When a warp executes a global load, its 32 addresses are first grouped into sectors (the coalescing step), and each sector is looked up in the SM's **L1 cache**, the 96 KB per SM that module 1 described as shared between L1 and shared memory. Sectors that miss go to the **L2 cache**, 4 MB shared by all 40 SMs, and sectors that miss there are fetched from DRAM. All DRAM traffic passes through L2.

Two statements in NVIDIA's *CUDA C++ Best Practices Guide* (section "Coalesced Access to Global Memory") pin down the behaviour that matters for this card, whose compute capability 7.5 is covered by its "6.0 or higher" rules: caching global loads in L1 is the default, and "the data access unit is 32-byte regardless of whether global loads are cached in L1 or not." So the sector is the unit at every level the SM talks to. The 128-byte cache line groups four sectors for the cache's bookkeeping, but a miss fetches only the sectors that are needed, not the whole line.

This explains why the sector count is a count of *requests* rather than of DRAM traffic. A sector requested twice in quick succession, by two warps of the same block or by one warp's misaligned read and its neighbour's, is fetched from DRAM once and served from cache the second time. The main article measured both effects: the wrong 2D mapping ran at 109 GB/s rather than the 46 of an uncached stride-32 gather, and the misaligned copy ran at full speed. A request that hits in cache is still not free, since L1 and L2 have their own bandwidth limits, but it is far cheaper than a DRAM trip.

## The 64-byte observation

The stride sweep fell below the sector model for strides above 8, and a model in which each lane's read costs a 64-byte piece rather than a 32-byte sector fit the measurement closely. Here is that fit in full, from the median of five sweeps on the reference card with a copy speed of 384 GB/s:

| stride | 64-byte pieces per warp | bytes moved per element | model (GB/s) | measured (GB/s) |
|---|---|---|---|---|
| 8 | 16 | $4 + 32 = 36$ | 85 | 87 |
| 9 | 18 | $4 + 36 = 40$ | 77 | 78 |
| 10 | 20 | $4 + 40 = 44$ | 70 | 71 |
| 12 | 24 | $4 + 48 = 52$ | 59 | 60 |
| 14 | 28 | $4 + 56 = 60$ | 51 | 52 |
| 16 and up | 32 | $4 + 64 = 68$ | 45 | 46 |

Before opening it: why does counting in 64-byte pieces change nothing for strides up to 8?

> **Answer:** For $s \le 8$ the lanes' reads form an unbroken run of $4s$ sectors, $128s$ bytes, starting at an aligned address. A run of $128s$ bytes covers exactly $2s$ whole 64-byte pieces, which is the same $128s$ bytes. Coarser counting only costs extra when the lanes leave gaps, which first happens above stride 8, when consecutive lanes are more than one sector apart.

The fit is good, but a fit is not a specification. NVIDIA does not publish a DRAM access granularity for this card, and several mechanisms could produce the same numbers (the memory controller fetching sectors in pairs, or L2 fetching a neighbouring sector speculatively). What the lab establishes is the behaviour, not its cause. A profiler such as Nsight Compute, which reports sectors requested from L2 and bytes read from DRAM separately, is the tool that would tell the mechanisms apart; module 11 introduces it.

## Where alignment comes from

The guarantee is in the Best Practices Guide: memory allocated through the CUDA runtime, such as `cudaMalloc()`, "is guaranteed to be aligned to at least 256 bytes." CuPy allocates from its own memory pool, which carves allocations out of larger blocks in units of 512 bytes (the pool's allocation unit; every CuPy array allocated in this lab started at a multiple of 512). Either way, element 0 of a fresh array sits at the start of a sector, and of a cache line.

Alignment is lost in three common ways:

- **Offsets in the index**, like `in[i + 1]` in a stencil, which reads each element's neighbour. The main article measured the cost on this card as nothing, because the extra sector is the neighbouring warp's.
- **Views and slices.** `x[1:]` in CuPy (or PyTorch) is a view that starts 4 bytes into the allocation. A kernel handed that view is misaligned without any offset in its code.
- **Row pitch.** In a row-major matrix, row $r$ starts at byte $4 r \cdot \texttt{cols}$, which is a multiple of 32 only if `cols` is a multiple of 8. In a $1000 \times 1500$ float matrix every odd-numbered row starts mid-sector: 1500 is not a multiple of 8, and row 1 starts at byte 6,000, which is $187.5$ sectors in. For such matrices CUDA offers `cudaMallocPitch`, which pads each row to an aligned length and returns the padded length, the **pitch**, for the kernel to index with.

A row that starts mid-sector costs at most one extra sector per warp request, the same as the misaligned copy. Pitch matters more for the 16-byte vector loads below, which *require* alignment.

## Wider loads: `float2` and `float4`

A thread can load more than 4 bytes in one instruction. CUDA's built-in vector types `float2` (8 bytes) and `float4` (16 bytes) are loaded by a single instruction when their address is aligned to their size:

```cuda
const float4* in4 = reinterpret_cast<const float4*>(in);
float4 v = in4[i];          // bytes 16i to 16i + 15, one instruction
```

A warp of such loads asks for $32 \times 16 = 512$ bytes, contiguous and aligned: 16 sectors, all fully used. The lab's `float4, contiguous` line prints exactly that. Coalescing is no better than with floats, which were already at 100%, but the same bytes now arrive with a quarter of the load instructions, which leaves the SM more room to keep loads in flight. Module 11 lists vector loads among the techniques that separate cuBLAS from a simple kernel. The cost is alignment: a `float4` load from an address that is not a multiple of 16 is not split into smaller loads, it faults with a misaligned-address error.

## Arrays of structures, structures of arrays

The data-layout decision that the sector count settles most often is how to store records with several fields. Take particles with a position and a mass:

```cuda
struct Particle { float x, y, z, mass; };   // 16 bytes
Particle* p;                                 // array of structures (AoS)

float* x; float* y; float* z; float* mass;   // structure of arrays (SoA)
```

A kernel that updates only the $x$ coordinates reads `p[i].x`. How many sectors does a warp touch with each layout, and at what efficiency?

> **Answer:** In AoS, lane $\ell$ reads the 4 bytes at offset $16\ell$: a stride of 4 floats, so by the main article's formula $4 \times 4 = 16$ sectors for 128 useful bytes, 25% efficiency. (The lab's `x field of an array of 16-byte structs` line.) In SoA, lane $\ell$ reads `x[i]`, contiguous floats: 4 sectors, 100%. The SoA kernel moves a quarter of the bytes.

If the kernel needs *every* field, AoS stops being wasteful: four loads per thread, `p[i].x` through `p[i].mass`, each touch the same 16 sectors, and the second to fourth find them in cache; better still, one `float4` load reads the whole record, 16 sectors for 512 useful bytes. The rule is to lay data out so that the fields read *together* are stored together, and a field read alone is stored alone. Deep-learning frameworks face the same choice for images, as NCHW (channels as separate planes, SoA-like) against NHWC (channels interleaved per pixel, AoS-like), and which is faster depends on which kernel reads it.

## Stores

Everything above was about loads. Stores are grouped into sectors the same way, which is why the Best Practices Guide speaks of "load/store efficiency", and this lab's kernels all keep their stores contiguous so that the loads are the only variable. Module 6 meets a kernel that cannot keep both contiguous at once, a matrix transpose, and uses shared memory to fix it.
