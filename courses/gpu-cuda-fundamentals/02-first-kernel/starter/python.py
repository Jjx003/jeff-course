"""
Your first CUDA kernels: an index writer, SAXPY, and a grid-stride SAXPY.

The kernels are CUDA C++ in the SRC string below, compiled at runtime by NVRTC
through CuPy. Python is only the host program: it allocates device memory,
copies data, launches kernels and checks results.

Graded output goes to stdout: exact integers from the two host-side helpers
and one True/False line per correctness check, identical on any NVIDIA GPU.
Timings, bandwidth and your device's name go to stderr, which is not graded,
because they are properties of your card rather than of your code.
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

import time

THREADS = 256                 # threads per block for every launch in this lab
BIG_N = 1 << 26               # 67M floats = 256 MB per array, for the timings
REFERENCE_COPY_GBPS = 360     # a plain device copy on the reference RTX 2070 SUPER

SRC = r"""
// Every thread writes its own global index. The simplest possible kernel:
// if this one is right, you have the indexing right.
extern "C" __global__
void write_index(int* out, int n)
{
    // TODO 1: compute this thread's global index i from blockIdx.x,
    // blockDim.x and threadIdx.x. The grid has more threads than elements
    // whenever n is not a multiple of the block size, so only threads with
    // i < n may write out[i] = i.
}

// y <- a * x + y, one thread per element.
extern "C" __global__
void saxpy(int n, float a, const float* x, float* y)
{
    // TODO 2: the same global index and the same bounds check as TODO 1,
    // then y[i] = a * x[i] + y[i].
}

// The same computation, correct for ANY grid size: each thread starts at its
// global index and jumps ahead by the total number of threads in the grid.
extern "C" __global__
void saxpy_grid_stride(int n, float a, const float* x, float* y)
{
    // TODO 3: start at this thread's global index and loop while i < n,
    // stepping by the total number of threads in the whole grid. The grid
    // may be much smaller OR larger than n; the loop must handle both.
}
"""

MOD = cp.RawModule(code=SRC)
write_index = MOD.get_function("write_index")
saxpy = MOD.get_function("saxpy")
saxpy_grid_stride = MOD.get_function("saxpy_grid_stride")


def ceil_div(n: int, b: int) -> int:
    """The number of blocks of b threads needed to give n elements one thread each.

    Integer arithmetic only: ceil_div(256, 256) == 1, ceil_div(257, 256) == 2.
    """
    # TODO 4: integer arithmetic only, no floats and no math.ceil.
    raise NotImplementedError("TODO 4: ceil_div")


def saxpy_bytes(n: int) -> int:
    """Bytes SAXPY must move between DRAM and the SMs for n float32 elements."""
    # TODO 5: count the bytes each element reads and writes.
    raise NotImplementedError("TODO 5: saxpy_bytes")


def run_saxpy(a: float, x, y) -> None:
    """Launch the one-thread-per-element saxpy kernel on device arrays x and y.

    CuPy launches with kernel(grid, block, args). Scalars must be converted to
    the exact C type the kernel declares.
    """
    # TODO 6: launch saxpy with enough blocks of THREADS threads to cover
    # x.size elements. The kernel's signature is (int n, float a, x, y).
    raise NotImplementedError("TODO 6: run_saxpy")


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


def host_data(n, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n).astype(np.float32),
            rng.standard_normal(n).astype(np.float32))


def check_index_covers(n):
    out = cp.full(n, -1, dtype=cp.int32)
    write_index((ceil_div(n, THREADS),), (THREADS,), (out, np.int32(n)))
    return np.array_equal(out.get(), np.arange(n, dtype=np.int32))


def check_index_stays_in_bounds(n):
    # Allocate a guard region after the n real elements and pass only n. A
    # thread that skips the bounds check writes its index into the guard.
    guard = 4096
    buf = cp.full(n + guard, -1, dtype=cp.int32)
    write_index((ceil_div(n, THREADS),), (THREADS,), (buf, np.int32(n)))
    return bool((buf[n:] == -1).all())


def check_saxpy(n, a=2.5, seed=0):
    xh, yh = host_data(n, seed)
    x, y = cp.asarray(xh), cp.asarray(yh)
    run_saxpy(a, x, y)
    ref = np.float32(a) * xh + yh
    return np.allclose(y.get(), ref, rtol=1e-6, atol=1e-6)


def check_saxpy_stays_in_bounds(n, a=2.5, seed=2):
    # Give saxpy views of the first n elements of larger buffers, so a thread
    # that skips the bounds check writes into the guard region after them.
    guard = 4096
    xh, yh = host_data(n + guard, seed)
    x, y = cp.asarray(xh), cp.asarray(yh)
    run_saxpy(a, x[:n], y[:n])
    return np.array_equal(y[n:].get(), yh[n:])


def check_grid_stride(n, blocks, a=-1.5, seed=1):
    xh, yh = host_data(n, seed)
    x, y = cp.asarray(xh), cp.asarray(yh)
    saxpy_grid_stride((blocks,), (THREADS,), (np.int32(n), np.float32(a), x, y))
    ref = np.float32(a) * xh + yh
    return np.allclose(y.get(), ref, rtol=1e-6, atol=1e-6)


def timings():
    err = sys.stderr
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    sms = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
    print(f"\n--- timings on {name} ({sms} SMs); not graded ---", file=err)

    n = BIG_N
    x = cp.ones(n, dtype=cp.float32)
    y = cp.ones(n, dtype=cp.float32)
    blocks = ceil_div(n, THREADS)

    # An idle GPU runs at low clocks and takes a moment to speed up. Keep it
    # busy for about half a second so the first measurement is not penalized.
    warm = cp.empty_like(x)
    for _ in range(200):
        warm[:] = x
    cp.cuda.Device().synchronize()

    def launch():
        saxpy((blocks,), (THREADS,), (np.int32(n), np.float32(0.5), x, y))

    # 1. The wrong way to time a kernel: a CPU stopwatch with no synchronize.
    launch()
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    launch()
    wrong = time.perf_counter() - t0
    cp.cuda.Device().synchronize()

    # 2. The right way: GPU events.
    t = gpu_time(launch)
    gbps = saxpy_bytes(n) / t / 1e9

    # 3. The practical ceiling on this card: a plain device-to-device copy.
    dst = cp.empty_like(x)
    t_copy = gpu_time(lambda: dst.__setitem__(slice(None), x))
    copy_gbps = 2 * 4 * n / t_copy / 1e9

    print(f"saxpy on {n:,} floats", file=err)
    print(f"  CPU stopwatch, no sync : {wrong * 1e6:9.1f} us   <- only the launch", file=err)
    print(f"  GPU events             : {t * 1e6:9.1f} us   <- the kernel", file=err)
    print(f"  effective bandwidth    : {gbps:7.0f} GB/s", file=err)
    print(f"  plain copy, same card  : {copy_gbps:7.0f} GB/s  "
          f"(reference RTX 2070 SUPER: ~{REFERENCE_COPY_GBPS})", file=err)
    print(f"  saxpy reaches {100 * gbps / copy_gbps:.0f}% of a plain copy", file=err)

    print("\nblock size sweep (same saxpy, same n):", file=err)
    for tpb in (32, 64, 128, 256, 512, 1024):
        b = ceil_div(n, tpb)
        tt = gpu_time(lambda: saxpy((b,), (tpb,), (np.int32(n), np.float32(0.5), x, y)))
        print(f"  {tpb:5d} threads/block: {saxpy_bytes(n) / tt / 1e9:6.0f} GB/s", file=err)

    print("\ngrid-stride saxpy, varying the number of blocks:", file=err)
    for mult in (1, 4, 16, 64):
        b = mult * sms
        tt = gpu_time(lambda: saxpy_grid_stride((b,), (THREADS,),
                                                (np.int32(n), np.float32(0.5), x, y)))
        print(f"  {b:6d} blocks ({mult:2d} per SM): {saxpy_bytes(n) / tt / 1e9:6.0f} GB/s",
              file=err)


def main():
    for n in (1, 256, 257, 1_000_003):
        try:
            value = ceil_div(n, THREADS)
        except NotImplementedError:
            value = "not implemented"
        print(f"blocks for n={n}, {THREADS} threads: {value}")
    try:
        value = saxpy_bytes(1_000_000)
    except NotImplementedError:
        value = "not implemented"
    print(f"saxpy bytes for n=1000000: {value}")

    check("index kernel covers every element", lambda: check_index_covers(1_000))
    check("index kernel writes nothing past n", lambda: check_index_stays_in_bounds(1_000))
    check("saxpy matches numpy (n=1)", lambda: check_saxpy(1))
    check("saxpy matches numpy (n=1000003)", lambda: check_saxpy(1_000_003))
    check("saxpy writes nothing past n", lambda: check_saxpy_stays_in_bounds(1_000))
    check("grid-stride saxpy is correct with only 4 blocks",
          lambda: check_grid_stride(1_000_003, 4))
    check("grid-stride saxpy is correct with more blocks than needed",
          lambda: check_grid_stride(1_000, 64))

    try:
        timings()
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
