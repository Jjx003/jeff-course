"""
A fused, numerically stable row softmax: one block per row, one kernel.

You write, in CUDA C++ in the SRC string below:

  1. warp_max / warp_sum    reduce 32 values across a warp with butterfly
                            shuffles, so every lane ends up with the answer
  2. block_max / block_sum  reduce across a whole block, and hand the answer
                            to every thread of the block
  3. softmax_rows           y = exp(x - rowmax) / rowsum, one block per row

plus two small Python functions that count the DRAM bytes per element of the
unfused (several CuPy kernels) and fused (your kernel) versions.

Graded output goes to stdout: exact integers from the two counting functions
and one True/False line per correctness check, identical on any NVIDIA GPU.
Results are compared with a float64 numpy reference within a stated
tolerance. Timings and bandwidth go to stderr, which is not graded.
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

THREADS = 256                 # threads per block (one block per row); must match BLOCK
TIMING_ELEMENTS = 1 << 24     # 16M floats = 64 MB per matrix, for the timings
REFERENCE_COPY_GBPS = 360     # a plain device copy on the reference RTX 2070 SUPER

SRC = r"""
#define BLOCK 256
#define WARPS (BLOCK / 32)
#define FULL_MASK 0xffffffffu
#define NEG_INF __int_as_float(0xff800000)   // -infinity as a float

// ---------------------------------------------------------------------------
// Warp level. Butterfly (xor) shuffles: at each step lane L swaps values with
// lane L ^ offset, and both combine. After offsets 16, 8, 4, 2, 1 every lane
// holds the reduction of all 32 inputs, not just lane 0.
// ---------------------------------------------------------------------------
__device__ float warp_max(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, offset));
    }
    return v;
}

__device__ float warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Block level. Every thread of the block calls these, and every thread gets
// the block-wide answer back. `scratch` is a __shared__ float[32] owned by the
// caller, and it is reused by consecutive calls.
// ---------------------------------------------------------------------------
__device__ float block_max(float v, float* scratch)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_max(v);                       // every lane: its warp's max
    if (lane == 0) {
        scratch[warp] = v;                 // one partial per warp
    }
    __syncthreads();                       // all partials written
    v = (lane < WARPS) ? scratch[lane] : NEG_INF;
    v = warp_max(v);                       // every warp reduces the partials,
                                           // so every thread gets the answer
    __syncthreads();                       // all partials read: scratch is free
    return v;
}

__device__ float block_sum(float v, float* scratch)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();
    v = (lane < WARPS) ? scratch[lane] : 0.0f;
    v = warp_sum(v);
    __syncthreads();
    return v;
}

// ---------------------------------------------------------------------------
// The fused kernel: block r owns row r. Three strided sweeps over the row;
// the row is read from DRAM once and the later sweeps hit in cache.
// ---------------------------------------------------------------------------
extern "C" __global__
void softmax_rows(const float* x, float* y, int rows, int cols)
{
    __shared__ float scratch[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;

    float m = NEG_INF;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        m = fmaxf(m, xr[j]);
    }
    m = block_max(m, scratch);             // the row max, in every thread

    float s = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        s += expf(xr[j] - m);              // every term is at most exp(0) = 1
    }
    s = block_sum(s, scratch);             // the row's normalizer, in every thread

    float inv = 1.0f / s;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        yr[j] = expf(xr[j] - m) * inv;
    }
}
"""

MOD = cp.RawModule(code=SRC)
softmax_rows = MOD.get_function("softmax_rows")


def unfused_bytes_per_element() -> int:
    """DRAM bytes per matrix element moved by softmax_unfused() below.

    Count every kernel CuPy launches: each reads its full-size float32 inputs
    from DRAM and writes its full-size output. Ignore the per-row vectors
    (the row max and row sum): they are one float per row, not per element.
    """
    # x.max: read x (4) | x - m: read x, write t (8) | exp(t): read t, write e (8)
    # e.sum: read e (4) | e / s: read e, write y (8)
    return 4 + 8 + 8 + 4 + 8


def fused_bytes_per_element() -> int:
    """DRAM bytes per element moved by softmax_rows, if each row is read from
    DRAM once (the later sweeps hit in cache) and written once."""
    return 4 + 4


def softmax_unfused(x):
    """Softmax over the last axis with CuPy array operations: five kernels."""
    m = x.max(axis=1, keepdims=True)
    e = cp.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


def run_softmax(x, y=None):
    """Launch the fused kernel on a (rows, cols) float32 device matrix."""
    rows, cols = x.shape
    if y is None:
        y = cp.empty_like(x)
    softmax_rows((rows,), (THREADS,), (x, y, np.int32(rows), np.int32(cols)))
    return y


# ----------------------------------------------------------------------------
# Harness: nothing below needs editing.
# ----------------------------------------------------------------------------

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


def reference(xh):
    """Stable softmax over the last axis in float64."""
    z = xh.astype(np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def logits(rows, cols, seed, scale=4.0, shift=0.0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, cols)) * scale + shift).astype(np.float32)


def close(got, xh):
    # float32 expf is within 2 ulp; the argument x - m carries a rounding of
    # 2^-24 * |x - m| (a few 1e-6 relative after exp for |x - m| up to ~40);
    # the row sum adds ~1e-6. So 1e-5 relative; the absolute floor only
    # matters for probabilities below 1e-7, where 1e-12 is still a tight test.
    return (np.isfinite(got).all()
            and np.allclose(got, reference(xh), rtol=1e-5, atol=1e-12))


def check_shapes(shapes, seed=0):
    for k, (rows, cols) in enumerate(shapes):
        xh = logits(rows, cols, seed + k)
        if not close(run_softmax(cp.asarray(xh)).get(), xh):
            return False
    return True


def check_rows_sum_to_one(rows=257, cols=1000):
    y = run_softmax(cp.asarray(logits(rows, cols, 7))).get().astype(np.float64)
    return np.abs(y.sum(axis=1) - 1.0).max() <= 1e-5


def check_large_logits():
    # Rows near +1000 (exp overflows float32 without the max subtraction) and
    # rows near -1000 (exp underflows to 0, so the sum would be 0).
    xh = logits(33, 777, 9, scale=4.0)
    xh[::2] += 1000.0
    xh[1::2] -= 1000.0
    return close(run_softmax(cp.asarray(xh)).get(), xh)


def check_stays_in_bounds(rows=5, cols=37):
    # x and y are views of the front of longer buffers. x's tail holds 1e30,
    # so a kernel that reads past the matrix takes 1e30 as the last row's max
    # and every exp underflows to 0. y's tail holds NaN and must still do so.
    guard = 4096
    size = rows * cols
    xh = logits(rows, cols, 13)
    xbuf = cp.full(size + guard, 1e30, dtype=cp.float32)
    xbuf[:size] = cp.asarray(xh.ravel())
    ybuf = cp.full(size + guard, np.nan, dtype=cp.float32)
    y = ybuf[:size].reshape(rows, cols)
    run_softmax(xbuf[:size].reshape(rows, cols), y)
    return bool(cp.isnan(ybuf[size:]).all()) and close(y.get(), xh)


def check_many_short_rows(rows=4096, cols=33, repeats=20):
    # Short rows finish their sweeps fast, which is where a missing barrier
    # between the two block reductions shows up, if it shows up at all.
    xh = logits(rows, cols, 17, scale=4.0, shift=-1000.0)
    x = cp.asarray(xh)
    y = cp.empty_like(x)
    ref = reference(xh)
    for _ in range(repeats):
        run_softmax(x, y)
        got = y.get()
        if not (np.isfinite(got).all() and np.allclose(got, ref, rtol=1e-5, atol=1e-12)):
            return False
    return True


def timings():
    err = sys.stderr
    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"\n--- timings on {props['name'].decode()} "
          f"({props['multiProcessorCount']} SMs); not graded ---", file=err)

    n = TIMING_ELEMENTS
    src = cp.ones(n, dtype=cp.float32)
    dst = cp.empty_like(src)
    copy_gbps = 8 * n / gpu_time(lambda: dst.__setitem__(slice(None), src)) / 1e9
    print(f"plain copy of {4 * n / 2**20:.0f} MB: {copy_gbps:.0f} GB/s "
          f"(reference RTX 2070 SUPER: ~{REFERENCE_COPY_GBPS})", file=err)
    print("softmax over a 64 MB matrix; GB/s counts the 8 bytes/element a", file=err)
    print("perfect kernel must move, so it is comparable with the copy:", file=err)
    print(f"  {'rows x cols':>14s}  {'unfused':>16s}  {'fused':>16s}  speedup", file=err)
    for cols in (128, 1024, 4096, 16384):
        rows = n // cols
        x = cp.asarray(logits(rows, cols, 1))
        y = cp.empty_like(x)
        t_un = gpu_time(lambda: softmax_unfused(x))
        t_fu = gpu_time(lambda: run_softmax(x, y))
        print(f"  {rows:>6d} x {cols:<6d}  {t_un * 1e3:6.2f} ms {8 * n / t_un / 1e9:4.0f} GB/s"
              f"  {t_fu * 1e3:6.2f} ms {8 * n / t_fu / 1e9:4.0f} GB/s   {t_un / t_fu:4.1f}x",
              file=err)

    # The naive formula on large logits, in numpy: overflow, then 0/0 or inf/inf.
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
        naive = np.exp(z) / np.exp(z).sum()
    print(f"\nnaive softmax of [1000, 1001, 1002] in float32: {naive}", file=err)


def main():
    for name, fn in (("unfused", unfused_bytes_per_element),
                     ("fused", fused_bytes_per_element)):
        try:
            value = fn()
        except NotImplementedError:
            value = "not implemented"
        print(f"{name} DRAM bytes per element: {value}")

    check("softmax matches numpy on tiny shapes (1x1, 3x7, 5x256, 2x300)",
          lambda: check_shapes([(1, 1), (3, 7), (5, 256), (2, 300)]))
    check("softmax matches numpy (257 x 1000, 64 x 4097)",
          lambda: check_shapes([(257, 1000), (64, 4097)], seed=10))
    check("every row sums to 1", check_rows_sum_to_one)
    check("stable on logits near +1000 and -1000", check_large_logits)
    check("reads and writes nothing past the end of the matrix", check_stays_in_bounds)
    check("correct on 4096 short rows near -1000, 20 runs", check_many_short_rows)

    try:
        timings()
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
