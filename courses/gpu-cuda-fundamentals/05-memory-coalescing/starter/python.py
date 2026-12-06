"""
Memory coalescing: count the sectors a warp touches, then measure what they cost.

You write one analytic function and two kernels:

- sectors_touched(): given the byte addresses the 32 lanes of a warp load,
  how many distinct 32-byte sectors must the memory system fetch?
- gather_strided: out[i] = in[(i * s) mod n], so consecutive threads read
  floats s apart. The timing sweep runs it for s = 1..32.
- add_bias: add a per-column bias to a row-major matrix with a 2D grid of 2D
  blocks, using the mapping that keeps each warp on one row. The harness also
  runs a provided kernel with the other mapping so you can see the cost.

Graded output goes to stdout: exact integers from sectors_touched() and
grid_for(), and one True/False line per correctness check, identical on any
NVIDIA GPU. Timings, bandwidth and your device's name go to stderr, which is
not graded. Lines starting with "@viz" feed the live chart in the Lab tab and
are stripped before grading.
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

import json

THREADS = 256                 # threads per block for the 1D kernels
BLOCK_2D = (32, 8)            # (x, y) threads per block for the 2D kernels
GATHER_N = 1 << 25            # 32M floats = 128 MB per array, for the timings
BIAS_ROWS, BIAS_COLS = 8192, 8192   # a 256 MB matrix, for the timings
REFERENCE_COPY_GBPS = 360     # a plain device copy on the reference RTX 2070 SUPER

SRC = r"""
// out[i] = in[(i * s) mod n]. Consecutive threads (consecutive i) read floats
// s apart, so s sets how spread out each warp's 32 loads are. The writes to
// out[i] stay contiguous whatever s is.
extern "C" __global__
void gather_strided(const float* in, float* out, int n, int s)
{
    // TODO 1: one thread per output element. Compute the global index i,
    // and if i < n, copy in[(i * s) % n] into out[i]. (i * s stays below
    // about 2^30 for every size this lab uses, so int arithmetic is fine.)
}

// out = x + bias, where x and out are row-major (rows x cols) matrices and
// bias has one entry per column. One thread per element, on a 2D grid of 2D
// blocks, with threadIdx.x walking along a row (across columns).
extern "C" __global__
void add_bias(const float* x, const float* bias, float* out, int rows, int cols)
{
    // TODO 2: compute this thread's column from the x components (blockIdx.x,
    // blockDim.x, threadIdx.x) and its row from the y components. The grid
    // overhangs the matrix on the right and at the bottom whenever cols or
    // rows is not a multiple of the block's size, so check BOTH bounds. Then
    // out = x + bias for this element. Element (row, col) of a row-major
    // rows x cols matrix lives at index row * cols + col.
}

// PROVIDED, for comparison: the same computation with the other mapping,
// threadIdx.x walking down a column (across rows). It is correct. It is slow.
extern "C" __global__
void add_bias_x_is_row(const float* x, const float* bias, float* out, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        int k = row * cols + col;
        out[k] = x[k] + bias[col];
    }
}

// PROVIDED, for the alignment experiment: a contiguous copy whose reads start
// `offset` floats into the input.
extern "C" __global__
void copy_offset(const float* in, float* out, int n, int offset)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i + offset];
    }
}
"""

MOD = cp.RawModule(code=SRC)
gather_strided = MOD.get_function("gather_strided")
add_bias = MOD.get_function("add_bias")
add_bias_x_is_row = MOD.get_function("add_bias_x_is_row")
copy_offset = MOD.get_function("copy_offset")


def sectors_touched(addresses, sector_bytes=32):
    """How many distinct sector_bytes-sized, sector_bytes-aligned pieces of
    memory the given byte addresses fall in.

    `addresses` holds the starting byte address of each lane's load. The loads
    in this lab never straddle a piece boundary (every element is naturally
    aligned), so each address lies in exactly one piece.
    """
    # TODO 3: which piece does one address fall in? Count the distinct pieces.
    # Lanes that land in the same piece share one fetch.
    raise NotImplementedError("TODO 3: sectors_touched")


def grid_for(rows, cols):
    """(blocks along x, blocks along y) for add_bias on a rows x cols matrix,
    with BLOCK_2D threads per block and x running across columns."""
    # TODO 4: BLOCK_2D is (threads along x, threads along y). x covers the
    # columns and y covers the rows; ceil_div (defined below) is available.
    raise NotImplementedError("TODO 4: grid_for")


# ----------------------------------------------------------------------------
# Harness: nothing below needs editing.
# ----------------------------------------------------------------------------

def ceil_div(n: int, b: int) -> int:
    """Blocks of b threads needed to give n elements one thread each (module 2)."""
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


def viz(**event):
    """One line of live-chart telemetry for the Lab tab (never graded)."""
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def warp(address_of_lane):
    """The 32 byte addresses one warp loads, lane 0 first."""
    return [address_of_lane(lane) for lane in range(32)]


# (description, lane -> byte address, bytes each lane loads). Addresses are
# relative to the start of an allocation, which CUDA aligns to 256 bytes.
PATTERNS = [
    ("float, contiguous", lambda l: 4 * l, 4),
    ("float, stride 2", lambda l: 8 * l, 4),
    ("float, stride 4", lambda l: 16 * l, 4),
    ("float, stride 8", lambda l: 32 * l, 4),
    ("float, stride 32", lambda l: 128 * l, 4),
    ("float, contiguous but shifted by one float", lambda l: 4 + 4 * l, 4),
    ("float, every lane the same address", lambda l: 0, 4),
    ("float, contiguous, lanes in scrambled order", lambda l: 4 * ((7 * l) % 32), 4),
    ("double, contiguous", lambda l: 8 * l, 8),
    ("float4, contiguous", lambda l: 16 * l, 16),
    ("x field of an array of 16-byte structs", lambda l: 16 * l, 4),
    ("column of a 1000 x 1500 float matrix", lambda l: 4 * 1500 * l, 4),
]


def print_sector_counts():
    for name, lane_addr, size in PATTERNS:
        addrs = warp(lane_addr)
        try:
            k = sectors_touched(addrs)
        except NotImplementedError:
            print(f"{name}: not implemented")
            continue
        useful = len({a + b for a in addrs for b in range(size)})
        print(f"{name}: {k} sectors, {useful} of {32 * k} bytes used "
              f"({100 * useful // (32 * k)}%)")
    for s in (1, 8, 16):
        try:
            k = sectors_touched(warp(lambda l: 4 * s * l), sector_bytes=64)
        except NotImplementedError:
            k = "not implemented"
        print(f"float, stride {s}, counted in 64-byte pieces: {k}")
    for rows, cols in ((1000, 1500), (33, 65), (1, 1)):
        try:
            value = grid_for(rows, cols)
        except NotImplementedError:
            value = "not implemented"
        print(f"grid for {rows} x {cols} with {BLOCK_2D[0]} x {BLOCK_2D[1]} blocks: {value}")


def run_gather(x, out, s):
    n = x.size
    gather_strided((ceil_div(n, THREADS),), (THREADS,), (x, out, np.int32(n), np.int32(s)))


def check_gather(n, strides, seed=0):
    xh = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    x = cp.asarray(xh)
    for s in strides:
        out = cp.full(n, np.nan, dtype=cp.float32)
        run_gather(x, out, s)
        ref = xh[(np.arange(n, dtype=np.int64) * s) % n]
        if not np.array_equal(out.get(), ref):
            return False
    return True


def check_gather_stays_in_bounds(n, s=3, seed=1):
    # Hand the kernel the first n elements of larger buffers: a thread that
    # skips the bounds check writes into the guard region after them.
    guard = 4096
    xh = np.random.default_rng(seed).standard_normal(n + guard).astype(np.float32)
    x = cp.asarray(xh)
    buf = cp.full(n + guard, -7.0, dtype=cp.float32)
    run_gather(x[:n], buf[:n], s)
    return bool((buf[n:] == -7.0).all())


def launch_add_bias(x, bias, out, rows, cols):
    gx, gy = grid_for(rows, cols)
    add_bias((gx, gy), BLOCK_2D, (x, bias, out, np.int32(rows), np.int32(cols)))


def launch_add_bias_x_is_row(x, bias, out, rows, cols):
    bx, by = BLOCK_2D
    add_bias_x_is_row((ceil_div(rows, bx), ceil_div(cols, by)), BLOCK_2D,
                      (x, bias, out, np.int32(rows), np.int32(cols)))


def bias_data(rows, cols, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, cols)).astype(np.float32),
            rng.standard_normal(cols).astype(np.float32))


def check_add_bias(rows, cols, seed=2):
    xh, bh = bias_data(rows, cols, seed)
    out = cp.full(rows * cols, np.nan, dtype=cp.float32)
    launch_add_bias(cp.asarray(xh), cp.asarray(bh), out, rows, cols)
    # One float add is correctly rounded on the GPU and in numpy alike, so the
    # results must match exactly. NaN marks any element nobody wrote.
    return np.array_equal(out.get().reshape(rows, cols), xh + bh)


def check_add_bias_stays_in_bounds(rows, cols, seed=3):
    guard = 4096
    xh, bh = bias_data(rows, cols, seed)
    buf = cp.full(rows * cols + guard, -7.0, dtype=cp.float32)
    launch_add_bias(cp.asarray(xh), cp.asarray(bh), buf[:rows * cols], rows, cols)
    return bool((buf[rows * cols:] == -7.0).all())


def timings(gather_ok, bias_ok):
    err = sys.stderr
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"\n--- timings on {name}; not graded ---", file=err)

    n = GATHER_N
    x = cp.ones(n + 32, dtype=cp.float32)      # 32 spare floats for copy_offset
    out = cp.empty(n, dtype=cp.float32)

    # The practical ceiling: a plain copy moves 8 bytes per element (4 read,
    # 4 written), all of them useful.
    t_copy = gpu_time(lambda: out.__setitem__(slice(None), x[:n]))
    copy_gbps = 8 * n / t_copy / 1e9
    print(f"plain copy, {n:,} floats: {copy_gbps:5.0f} GB/s "
          f"(reference RTX 2070 SUPER: ~{REFERENCE_COPY_GBPS})", file=err)

    # 1. The stride sweep. "Useful" GB/s counts only the 8 bytes per element
    # the program asked for. The model assumes DRAM moves bytes at the copy's
    # rate, and that each element costs 4 bytes written plus its share of the
    # sectors its warp's loads touch (sectors * 32 bytes / 32 lanes = sectors).
    if not gather_ok:
        print("\n(stride sweep skipped until the strided gather checks pass)", file=err)
    else:
        stride_sweep(n, x, out, copy_gbps)
    add_bias_timings(bias_ok)
    alignment_timings(n, x, out)


def stride_sweep(n, x, out, copy_gbps):
    err = sys.stderr
    viz(t="run", env="memory-coalescing")
    print("\nstrided gather out[i] = in[(i*s) % n]; useful GB/s:", file=err)
    print("  stride   measured   sector model   64-byte model", file=err)
    for s in range(1, 33):
        t = gpu_time(lambda: gather_strided((ceil_div(n, THREADS),), (THREADS,),
                                            (x, out, np.int32(n), np.int32(s))))
        gbps = 8 * n / t / 1e9
        addrs = warp(lambda l: 4 * s * l)
        try:
            model = copy_gbps * 8 / (4 + sectors_touched(addrs))
            model64 = copy_gbps * 8 / (4 + 2 * sectors_touched(addrs, 64))
            cols = f"{model:10.0f}   {model64:13.0f}"
        except NotImplementedError:
            model, cols = None, "  (write sectors_touched to see the model)"
        print(f"  {s:6d}   {gbps:8.0f}   {cols}", file=err)
        viz(t="metric", s="gather: useful GB/s vs stride", x=s, y=round(gbps, 1))
        if model is not None:
            viz(t="metric", s="sector model: predicted GB/s", x=s, y=round(model, 1))


def add_bias_timings(bias_ok):
    # 2. The 2D mapping, right and wrong.
    err = sys.stderr
    rows, cols = BIAS_ROWS, BIAS_COLS
    xm = cp.ones(rows * cols, dtype=cp.float32)
    bias = cp.ones(cols, dtype=cp.float32)
    om = cp.empty_like(xm)
    moved = 8 * rows * cols
    print(f"\nadd_bias on a {rows} x {cols} matrix:", file=err)
    if bias_ok:
        t_good = gpu_time(lambda: launch_add_bias(xm, bias, om, rows, cols))
        print(f"  threadIdx.x -> column (yours): {moved / t_good / 1e9:5.0f} GB/s", file=err)
    else:
        print("  threadIdx.x -> column (yours): skipped until the add_bias checks pass",
              file=err)
    t_bad = gpu_time(lambda: launch_add_bias_x_is_row(xm, bias, om, rows, cols))
    print(f"  threadIdx.x -> row (provided): {moved / t_bad / 1e9:5.0f} GB/s", file=err)


def alignment_timings(n, x, out):
    # 3. Misalignment: shift a contiguous copy by one float.
    err = sys.stderr
    print("\ncontiguous copy, reads shifted by k floats:", file=err)
    for k in (0, 1):
        t = gpu_time(lambda: copy_offset((ceil_div(n, THREADS),), (THREADS,),
                                         (x, out, np.int32(n), np.int32(k))))
        print(f"  k = {k}: {8 * n / t / 1e9:5.0f} GB/s", file=err)


def main():
    print_sector_counts()

    gather_ok = all([
        check("strided gather matches numpy (n=1000003; s = 1, 2, 7, 32)",
              lambda: check_gather(1_000_003, (1, 2, 7, 32))),
        check("strided gather matches numpy (n=5, s=3)", lambda: check_gather(5, (3,))),
        check("strided gather writes nothing past n",
              lambda: check_gather_stays_in_bounds(1_000)),
    ])
    bias_ok = all([
        check("add_bias matches numpy (1000 x 1500)", lambda: check_add_bias(1000, 1500)),
        check("add_bias matches numpy (33 x 65)", lambda: check_add_bias(33, 65)),
        check("add_bias matches numpy (7 x 3, smaller than one block)",
              lambda: check_add_bias(7, 3)),
        check("add_bias writes nothing outside the matrix (33 x 65)",
              lambda: check_add_bias_stays_in_bounds(33, 65)),
    ])

    try:
        timings(gather_ok, bias_ok)
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
