"""
Parallel reduction: four ways to add up an array on the GPU.

You write, in CUDA C++ in the SRC string below:

  1. reduce_atomic      every thread atomicAdds its element into one counter
  2. reduce_tree        a block adds its elements pairwise in shared memory,
                        halving the number of active threads each step, then
                        one atomicAdd per block
  3. warp_reduce_sum    a warp adds 32 values with register shuffles
     block_reduce_sum   the tree, finished by one warp's shuffles
  4. grid_stride_sum    each thread first adds many elements in a register,
                        then one block reduction and one atomic per block

plus two small Python functions that count the tree's steps and additions.

Graded output goes to stdout: exact integers from the two counting functions
and one True/False line per correctness check, identical on any NVIDIA GPU.
Integer sums are checked exactly; the one float32 sum is checked against a
float64 reference with a tolerance the theory page derives. Timings and
bandwidth go to stderr, which is not graded.
"""

# --- Environment plumbing (not course content) -----------------------------
# uv runs this file in a layered environment whose packages are invisible to
# site.getsitepackages(), which is where CuPy looks for the CUDA headers and
# the NVRTC compiler that ship as pip wheels. Point it at them, then check
# there is a GPU at all.
import site
import sys
import warnings

_site_packages = site.getsitepackages
site.getsitepackages = lambda: list(dict.fromkeys(
    _site_packages() + [p for p in sys.path if p.endswith("site-packages")]))
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
except Exception as exc:  # no driver, no GPU, or CuPy failed to load
    print(f"This lab needs an NVIDIA GPU with a recent driver: {exc}", file=sys.stderr)
    sys.exit(1)
import numpy as np
# ---------------------------------------------------------------------------

THREADS = 256                 # threads per block; must match BLOCK in SRC
BIG_N = 1 << 26               # 67M int32 = 256 MB, for the timings
REFERENCE_READ_GBPS = 380     # a read-only pass on the reference RTX 2070 SUPER (350-410)

SRC = r"""
#define BLOCK 256   // every kernel below is launched with exactly this many threads

// ---------------------------------------------------------------------------
// Variant 1: one global counter, one atomic per element.
// ---------------------------------------------------------------------------
extern "C" __global__
void reduce_atomic(const int* x, int n, int* out)
{
    // TODO 1: each thread with a valid global index i adds x[i] into *out.
    // A plain `*out += x[i]` is a race; use atomicAdd(address, value).
}

// ---------------------------------------------------------------------------
// Variant 2: a tree in shared memory with sequential addressing.
// Step s: the first s threads each add the element s places above them.
// ---------------------------------------------------------------------------
extern "C" __global__
void reduce_tree(const int* x, int n, int* out)
{
    // TODO 2: declare __shared__ int sdata[BLOCK]. Each thread copies its
    // element into sdata[threadIdx.x], or 0 if its global index is >= n, so a
    // partial last block (or n smaller than one block) adds nothing extra.
    // Then halve: for s = blockDim.x/2, blockDim.x/4, ..., 1, the threads
    // with threadIdx.x < s add sdata[threadIdx.x + s] into sdata[threadIdx.x].
    // Every thread must pass a __syncthreads() after the load and after each
    // step, including the threads that did no adding. Finally thread 0 adds
    // the block's total, sdata[0], into *out; other blocks are doing the same.
}

// ---------------------------------------------------------------------------
// Variant 3: finish the tree inside one warp with register shuffles.
// ---------------------------------------------------------------------------

// Sum v across the 32 lanes of the calling warp. All 32 lanes must call it.
// Afterwards lane 0 holds the warp's total (other lanes hold partial sums).
template <typename T>
__device__ T warp_reduce_sum(T v)
{
    // TODO 3: five steps. At offset 16, 8, 4, 2, 1 add the value held by the
    // lane `offset` places above: v += __shfl_down_sync(0xffffffffu, v, offset).
    // (The mask says all 32 lanes take part.)
    return v;
}

// Sum v across the whole block. Every thread of the block must call it.
// The tree runs in shared memory until 64 values remain; warp 0 adds those
// pairwise into 32 registers and shuffles. Thread 0 gets the total.
template <typename T>
__device__ T block_reduce_sum(T v)
{
    // TODO 4: the TODO 2 tree over a __shared__ T sdata[BLOCK], but stop the
    // halving while 64 values remain (run it only while s > 32). Then the 32
    // threads of warp 0 each add sdata[tid] + sdata[tid + 32] and pass that
    // to warp_reduce_sum. Return the result; only thread 0's copy is used.
    return v;
}

extern "C" __global__
void reduce_tree_shuffle(const int* x, int n, int* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = block_reduce_sum((i < n) ? x[i] : 0);
    if (threadIdx.x == 0) {
        atomicAdd(out, total);
    }
}

// ---------------------------------------------------------------------------
// Variant 4: each thread sums many elements first (grid-stride), so the tree
// and the atomic are paid once per block of a small grid, not per 256 elements.
// ---------------------------------------------------------------------------
template <typename T>
__device__ void grid_stride_sum(const T* x, int n, T* out)
{
    // TODO 5: a grid-stride loop (module 2) that adds every element this
    // thread visits into a local T sum starting at 0. Then reduce the block's
    // sums with block_reduce_sum, and thread 0 atomicAdds the result to *out.
    // The grid may have far fewer, or more, threads than n.
}

extern "C" __global__
void reduce_grid_stride_i32(const int* x, int n, int* out) { grid_stride_sum(x, n, out); }

extern "C" __global__
void reduce_grid_stride_f32(const float* x, int n, float* out) { grid_stride_sum(x, n, out); }

// ---------------------------------------------------------------------------
// Harness kernels (not TODOs).
// ---------------------------------------------------------------------------

// One warp: out[lane] = warp_reduce_sum(x[lane]).
extern "C" __global__
void warp_sum_test(const int* x, int* out)
{
    out[threadIdx.x] = warp_reduce_sum(x[threadIdx.x]);
}

// Variant 1 again, but the compiler cannot prove every thread uses the same
// address (zero is 0 at run time), so it cannot merge a warp's 32 atomics into
// one. This is what one-atomic-per-element really costs.
extern "C" __global__
void reduce_atomic_opaque(const int* x, int n, int* out, int zero)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(out + threadIdx.x * zero, x[i]);
    }
}

// The read ceiling: touch every element once and write (almost) nothing.
// The impossible-looking test stops the compiler deleting the loads.
extern "C" __global__
void read_probe(const int* x, int n, int* out)
{
    int acc = 0;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc ^= x[i];
    }
    if (acc == 0x7fffffff) {
        out[0] = acc;
    }
}
"""

MOD = cp.RawModule(code=SRC, options=("--std=c++14",))
reduce_atomic = MOD.get_function("reduce_atomic")
reduce_tree = MOD.get_function("reduce_tree")
reduce_tree_shuffle = MOD.get_function("reduce_tree_shuffle")
reduce_grid_stride_i32 = MOD.get_function("reduce_grid_stride_i32")
reduce_grid_stride_f32 = MOD.get_function("reduce_grid_stride_f32")
warp_sum_test = MOD.get_function("warp_sum_test")
read_probe = MOD.get_function("read_probe")
reduce_atomic_opaque = MOD.get_function("reduce_atomic_opaque")


def tree_steps(block: int) -> int:
    """Barrier-separated halving steps for a tree over `block` values.

    `block` is a power of two. Each step halves the number of live partial
    sums, so the tree over 256 values takes 8 steps.
    """
    # TODO 6: integers only; no floating-point log.
    raise NotImplementedError("TODO 6: tree_steps")


def tree_additions(block: int) -> int:
    """Total additions the tree performs over `block` values (a power of two)."""
    # TODO 7: count what each addition does to the number of partial sums.
    raise NotImplementedError("TODO 7: tree_additions")


# ----------------------------------------------------------------------------
# Harness: nothing below needs editing.
# ----------------------------------------------------------------------------

def ceil_div(n: int, b: int) -> int:
    return (n + b - 1) // b


def gpu_time(fn, reps=20):
    """Average seconds per call of fn, timed on the GPU with events.

    Kernel launches return immediately, so a CPU stopwatch around a launch
    measures only the launch. Events are recorded into the GPU's own queue
    and timestamp when the GPU actually reaches them.
    """
    fn()                                   # warm-up: compile + first touch
    cp.cuda.Device().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / reps / 1e3


def check(name, fn):
    """Run one graded check; print `name: True/False` on stdout, never crash."""
    try:
        ok = bool(fn())
    except NotImplementedError as exc:
        ok = False
        print(f"  ({name}) not implemented yet: {exc}", file=sys.stderr)
    except Exception as exc:
        ok = False
        print(f"  ({name}) raised {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"{name}: {ok}")
    return ok


def resident_grid():
    """Enough blocks to fill every SM once: SMs x (resident threads / THREADS)."""
    props = cp.cuda.runtime.getDeviceProperties(0)
    return props["multiProcessorCount"] * (props["maxThreadsPerMultiProcessor"] // THREADS)


def int_data(n, seed):
    """Signed ints in [-1000, 1000]; sums of a million of them fit in int32."""
    x = np.random.default_rng(seed).integers(-1000, 1001, n).astype(np.int32)
    if int(x.sum()) == 0:                  # an all-zero answer would pass unwritten
        x[0] += 1
    return x


def run_sum(kernel, x, blocks=None):
    """Launch one of the int reductions on device array x; return the int sum."""
    n = x.size
    out = cp.zeros(1, dtype=cp.int32)
    kernel((blocks or ceil_div(n, THREADS),), (THREADS,), (x, np.int32(n), out))
    return int(out.get()[0])


def check_exact(kernel, sizes, blocks=None, seed=0):
    for n in sizes:
        xh = int_data(n, seed + n)
        if run_sum(kernel, cp.asarray(xh), blocks) != int(xh.sum()):
            return False
    return True


def check_ignores_tail(kernel, n=1000, blocks=None):
    # Hand the kernel a view of the first n elements of a longer buffer whose
    # tail is filled with 7s. A kernel that reads past n adds some of them.
    guard = 4096
    xh = int_data(n, 11)
    buf = cp.asarray(np.concatenate([xh, np.full(guard, 7, np.int32)]))
    return run_sum(kernel, buf[:n], blocks) == int(xh.sum())


def check_warp_shuffle():
    # Distinct powers of two in the low lanes and 1000+lane in the high ones:
    # a lane counted twice, or skipped, changes the total visibly.
    xh = np.array([1 << k for k in range(16)] + [1000 + k for k in range(16, 32)],
                  dtype=np.int32)
    out = cp.zeros(32, dtype=cp.int32)
    warp_sum_test((1,), (32,), (cp.asarray(xh), out))
    return int(out.get()[0]) == int(xh.sum())


def check_float(n=(1 << 20) + 7, blocks=64, seed=5):
    xh = np.random.default_rng(seed).random(n, dtype=np.float32)
    out = cp.zeros(1, dtype=cp.float32)
    reduce_grid_stride_f32((blocks,), (THREADS,), (cp.asarray(xh), np.int32(n), out))
    got = float(out.get()[0])
    ref = float(xh.astype(np.float64).sum())
    # Each float32 addition may be off by 2^-24 relative. The longest chain of
    # additions any element passes through here is 65 in a thread's loop, 8 in
    # the block tree and 64 in the atomics: about 137, so the error is at most
    # 137 * 2^-24 * sum|x| = 8.2e-6 * sum|x|. Allow 1e-5.
    return abs(got - ref) <= 1e-5 * float(np.abs(xh).astype(np.float64).sum())


def timings():
    err = sys.stderr
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode()
    print(f"\n--- timings on {name} ({props['multiProcessorCount']} SMs); not graded ---",
          file=err)

    n = BIG_N
    xh = np.random.default_rng(3).integers(-8, 9, n).astype(np.int32)
    x = cp.asarray(xh)
    out = cp.zeros(1, dtype=cp.int32)
    full = ceil_div(n, THREADS)
    grid = resident_grid()

    def rate(fn):
        return 4 * n / gpu_time(fn) / 1e9

    rows = [
        ("1. atomic per element", lambda: reduce_atomic(
            (full,), (THREADS,), (x, np.int32(n), out))),
        ("1'. same, no warp merging", lambda: reduce_atomic_opaque(
            (full,), (THREADS,), (x, np.int32(n), out, np.int32(0)))),
        ("2. shared-memory tree", lambda: reduce_tree(
            (full,), (THREADS,), (x, np.int32(n), out))),
        ("3. tree + warp shuffle", lambda: reduce_tree_shuffle(
            (full,), (THREADS,), (x, np.int32(n), out))),
        (f"4. grid-stride, {grid} blocks", lambda: reduce_grid_stride_i32(
            (grid,), (THREADS,), (x, np.int32(n), out))),
        ("cp.sum (CuPy's own)", lambda: x.sum()),
        ("read-only pass (ceiling)", lambda: read_probe(
            (grid,), (THREADS,), (x, np.int32(n), out))),
    ]
    print(f"sum of {n:,} int32 ({4 * n / 2**20:.0f} MB), GB/s read:", file=err)
    for label, fn in rows:
        print(f"  {label:32s} {rate(fn):7.0f} GB/s", file=err)
    print(f"  (reference RTX 2070 SUPER read-only pass: ~{REFERENCE_READ_GBPS} GB/s)",
          file=err)

    # Float sums: the order of the per-block atomics changes from run to run.
    fh = np.random.default_rng(4).random(1 << 24, dtype=np.float32)
    f = cp.asarray(fh)
    fout = cp.zeros(1, dtype=cp.float32)
    results = set()
    for _ in range(20):
        fout.fill(0)
        reduce_grid_stride_f32((grid,), (THREADS,), (f, np.int32(f.size), fout))
        results.add(float(fout.get()[0]))
    exact = fh.astype(np.float64).sum()
    print(f"\nfloat32 sum of {f.size:,} values in [0, 1), 20 runs of variant 4:", file=err)
    print(f"  distinct results      : {len(results)}", file=err)
    print(f"  spread across runs    : {max(results) - min(results):.3g}", file=err)
    print(f"  worst error vs float64: {max(abs(r - exact) for r in results):.3g}"
          f"  (relative {max(abs(r - exact) for r in results) / exact:.1e})", file=err)
    print(f"  numpy float32 error   : {abs(float(fh.sum()) - exact):.3g}", file=err)


def main():
    for b in (256, 1024):
        try:
            value = tree_steps(b)
        except NotImplementedError:
            value = "not implemented"
        print(f"tree steps for {b} values: {value}")
    try:
        value = tree_additions(256)
    except NotImplementedError:
        value = "not implemented"
    print(f"tree additions for 256 values: {value}")

    big = (1 << 20) + 7
    check("atomic sum exact (n = 1, 33, 1000)",
          lambda: check_exact(reduce_atomic, (1, 33, 1000)))
    check("atomic sum exact (n = 2^20 + 7)",
          lambda: check_exact(reduce_atomic, (big,)))
    check("tree sum exact for n under one block (n = 1, 31, 33, 200)",
          lambda: check_exact(reduce_tree, (1, 31, 33, 200)))
    check("tree sum exact across many blocks (n = 1000, 2^20 + 7)",
          lambda: check_exact(reduce_tree, (1000, big)))
    check("tree sum ignores values past n",
          lambda: check_ignores_tail(reduce_tree))
    check("warp shuffle leaves the warp's total in lane 0", check_warp_shuffle)
    check("tree + shuffle sum exact (n = 1, 33, 200, 1000, 2^20 + 7)",
          lambda: check_exact(reduce_tree_shuffle, (1, 33, 200, 1000, big)))
    check("tree + shuffle sum ignores values past n",
          lambda: check_ignores_tail(reduce_tree_shuffle))
    check("grid-stride sum exact with only 3 blocks (n = 2^20 + 7)",
          lambda: check_exact(reduce_grid_stride_i32, (big,), blocks=3))
    check("grid-stride sum exact with more blocks than needed (n = 1, 1000)",
          lambda: check_exact(reduce_grid_stride_i32, (1, 1000), blocks=64))
    check("grid-stride sum ignores values past n",
          lambda: check_ignores_tail(reduce_grid_stride_i32, blocks=2))
    check("float32 grid-stride sum within tolerance of float64 (n = 2^20 + 7, 64 blocks)",
          check_float)

    try:
        timings()
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
