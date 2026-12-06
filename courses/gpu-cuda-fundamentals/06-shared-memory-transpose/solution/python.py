"""
Shared memory: a matrix transpose that is coalesced on both sides.

You write one analytic function and three kernels:

- bank_conflict_ways(): given the 32-bit word each lane of a warp reads from
  shared memory, how many passes does the request need?
- transpose_naive: one thread per element, reads coalesced, writes strided.
- transpose_tiled: a block stages a 32 x 32 tile in shared memory so that both
  its global reads and its global writes are coalesced.
- transpose_padded: the same kernel with the tile padded to 32 x 33 floats,
  which removes the bank conflicts of the tiled version.

Graded output goes to stdout: exact integers from bank_conflict_ways() and one
True/False line per correctness check, identical on any NVIDIA GPU. Timings,
bandwidth and your device's name go to stderr, which is not graded.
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

TILE = 32                     # must match #define TILE in SRC
BLOCK = (TILE, TILE)          # one thread per tile element: 1024 threads
BIG_ROWS, BIG_COLS = 8192, 8192   # a 256 MB matrix, for the timings
REFERENCE_COPY_GBPS = 360     # a plain device copy on the reference RTX 2070 SUPER

SRC = r"""
#define TILE 32

// Every kernel here computes out = transpose(in), where in is a row-major
// rows x cols matrix and out is a row-major cols x rows matrix:
//
//     out[c * rows + r] = in[r * cols + c]
//
// All three are launched the same way: a grid of TILE x TILE blocks laid over
// `in`, blockIdx.x counting tiles along a row of `in` (across its columns) and
// blockIdx.y counting tiles down its rows. Block (bx, by) owns the tile of
// `in` whose top-left element is (row by * TILE, column bx * TILE).

extern "C" __global__
void transpose_naive(const float* in, float* out, int rows, int cols)
{
    int c = blockIdx.x * TILE + threadIdx.x;   // x walks along a row of in
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) {
        out[c * rows + r] = in[r * cols + c];  // read coalesced, write strided
    }
}

extern "C" __global__
void transpose_tiled(const float* in, float* out, int rows, int cols)
{
    __shared__ float tile[TILE][TILE];

    // Phase 1: read the tile of `in` row by row. A warp is one row of the
    // block (fixed threadIdx.y, threadIdx.x = 0..31), so its 32 reads are
    // 32 consecutive floats of `in`: coalesced.
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) {
        tile[threadIdx.y][threadIdx.x] = in[r * cols + c];
    }

    // Every element this block will write was loaded by some OTHER thread.
    __syncthreads();

    // Phase 2: write the tile of `out`. Block (bx, by)'s data lands in the
    // tile of `out` at (row bx * TILE, column by * TILE): the block indices
    // swap roles. threadIdx.x again walks along a row, now a row of `out`,
    // so the 32 writes of a warp are 32 consecutive floats: coalesced. The
    // element going to out(orow, oc) is in(oc, orow), which sits in the tile
    // at [oc - by * TILE][orow - bx * TILE] = [threadIdx.x][threadIdx.y].
    int oc = blockIdx.y * TILE + threadIdx.x;    // a column of out = a row of in
    int orow = blockIdx.x * TILE + threadIdx.y;  // a row of out = a column of in
    if (orow < cols && oc < rows) {
        out[orow * rows + oc] = tile[threadIdx.x][threadIdx.y];
    }
}

extern "C" __global__
void transpose_padded(const float* in, float* out, int rows, int cols)
{
    // One unused float at the end of every tile row. Column reads in phase 2
    // now step 33 words at a time instead of 32, which spreads them over all
    // 32 banks. Nothing else changes.
    __shared__ float tile[TILE][TILE + 1];

    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) {
        tile[threadIdx.y][threadIdx.x] = in[r * cols + c];
    }
    __syncthreads();
    int oc = blockIdx.y * TILE + threadIdx.x;
    int orow = blockIdx.x * TILE + threadIdx.y;
    if (orow < cols && oc < rows) {
        out[orow * rows + oc] = tile[threadIdx.x][threadIdx.y];
    }
}

// PROVIDED, for the timings: a plain copy with the same launch shape, the
// ceiling a transpose is aiming for.
extern "C" __global__
void copy_tiled_shape(const float* in, float* out, int rows, int cols)
{
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) {
        out[r * cols + c] = in[r * cols + c];
    }
}

// PROVIDED, for the timings: every lane of every warp reads shared-memory
// word (lane * stride) mod 2048, over and over. Each read's address depends on
// the value just read (always 0, but the compiler cannot know that), so the
// reads cannot be hoisted or merged. The time per read tracks the number of
// passes the bank hardware needs.
extern "C" __global__
void bank_probe(float* out, int stride, int iters)
{
    __shared__ float s[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s[i] = 0.0f;
    __syncthreads();
    int idx = ((threadIdx.x & 31) * stride) & 2047;
    float acc = 0.0f;
    for (int k = 0; k < iters; ++k) {
        float v = s[idx];
        acc += v;
        idx += (int)v;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
"""

MOD = cp.RawModule(code=SRC)
KERNELS = {name: MOD.get_function(f"transpose_{name}") for name in ("naive", "tiled", "padded")}
copy_tiled_shape = MOD.get_function("copy_tiled_shape")
bank_probe = MOD.get_function("bank_probe")


def bank_conflict_ways(words):
    """How many passes shared memory needs to serve one warp's 32 reads.

    `words` holds the index of the 32-bit word each lane reads (byte address
    // 4). Word w lives in bank w % 32. Lanes reading the SAME word are served
    together (a broadcast); DIFFERENT words in the same bank take one pass
    each. The answer is the largest number of distinct words any one bank is
    asked for (1 means conflict-free).
    """
    per_bank = {}
    for w in set(words):                      # a repeated word costs nothing extra
        per_bank[w % 32] = per_bank.get(w % 32, 0) + 1
    return max(per_bank.values())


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


# (description, lane -> word index). The tile patterns are the reads a warp
# with threadIdx.y = 5 makes in the tiled kernels.
PATTERNS = [
    ("row of a [32][32] tile, tile[5][lane]", lambda l: 5 * 32 + l),
    ("column of a [32][32] tile, tile[lane][5]", lambda l: l * 32 + 5),
    ("column of a [32][33] tile, tile[lane][5]", lambda l: l * 33 + 5),
    ("column of a [32][34] tile, tile[lane][5]", lambda l: l * 34 + 5),
    ("words with stride 2", lambda l: 2 * l),
    ("words with stride 3", lambda l: 3 * l),
    ("words with stride 4", lambda l: 4 * l),
    ("words with stride 16", lambda l: 16 * l),
    ("every lane the same word", lambda l: 7),
    ("pairs of lanes share a word", lambda l: l // 2),
    ("lanes l and l + 16 share a word, all in bank 0", lambda l: (l % 16) * 32),
    ("column of a [32][32] tile, XOR-swizzled", lambda l: l * 32 + (5 ^ l)),
]


def print_bank_ways():
    for name, word_of_lane in PATTERNS:
        try:
            ways = bank_conflict_ways([word_of_lane(lane) for lane in range(32)])
        except NotImplementedError:
            ways = "not implemented"
        print(f"{name}: {ways}")


def launch(kernel, x, out, rows, cols):
    grid = (ceil_div(cols, TILE), ceil_div(rows, TILE))
    kernel(grid, BLOCK, (x, out, np.int32(rows), np.int32(cols)))


def check_transpose(kernel, shapes, seed=0):
    rng = np.random.default_rng(seed)
    for rows, cols in shapes:
        xh = rng.standard_normal((rows, cols)).astype(np.float32)
        out = cp.full(rows * cols, np.nan, dtype=cp.float32)
        launch(kernel, cp.asarray(xh), out, rows, cols)
        # A transpose only moves values, so the result must match exactly.
        # NaN marks any element nobody wrote.
        if not np.array_equal(out.get().reshape(cols, rows), xh.T):
            return False
    return True


def check_stays_in_bounds(kernel, rows, cols, seed=1):
    # Hand the kernel the first rows * cols floats of a larger buffer: a thread
    # that skips a bounds check on its store writes into the guard after them.
    guard = 8192
    xh = np.random.default_rng(seed).standard_normal(rows * cols).astype(np.float32)
    buf = cp.full(rows * cols + guard, -7.0, dtype=cp.float32)
    launch(kernel, cp.asarray(xh), buf[:rows * cols], rows, cols)
    return bool((buf[rows * cols:] == -7.0).all())


SQUARE = [(64, 64)]
AWKWARD = [(1000, 1500), (33, 65), (65, 33), (1, 1)]


def timings(passed):
    err = sys.stderr
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(f"\n--- timings on {name}; not graded ---", file=err)

    rows, cols = BIG_ROWS, BIG_COLS
    x = cp.ones(rows * cols, dtype=cp.float32)
    out = cp.empty_like(x)
    moved = 8 * rows * cols          # every element read once and written once
    t = gpu_time(lambda: launch(copy_tiled_shape, x, out, rows, cols))
    copy_gbps = moved / t / 1e9
    print(f"{rows} x {cols} floats (reference RTX 2070 SUPER copy: ~{REFERENCE_COPY_GBPS} GB/s)",
          file=err)
    print(f"  plain copy       : {copy_gbps:5.0f} GB/s", file=err)
    for kname, kernel in KERNELS.items():
        if not passed[kname]:
            print(f"  transpose_{kname:7s}: skipped until its checks pass", file=err)
            continue
        t = gpu_time(lambda: launch(kernel, x, out, rows, cols))
        gbps = moved / t / 1e9
        print(f"  transpose_{kname:7s}: {gbps:5.0f} GB/s  ({100 * gbps / copy_gbps:3.0f}% of copy)",
              file=err)

    print("\nshared-memory reads, time per read relative to stride 1:", file=err)
    probe_out = cp.empty(320 * 256, dtype=cp.float32)
    base = None
    for stride in (1, 0, 2, 3, 4, 8, 16, 32, 33, 34):
        # Best of three: the probe is short, so a stray desktop redraw can
        # distort one measurement.
        t = min(gpu_time(lambda: bank_probe((320,), (256,), (probe_out, np.int32(stride),
                                                              np.int32(4096))), reps=10)
                for _ in range(3))
        base = base or t
        try:
            ways = bank_conflict_ways([(lane * stride) % 2048 for lane in range(32)])
        except NotImplementedError:
            ways = "?"
        print(f"  word stride {stride:2d}: x{t / base:5.2f}   (your bank_conflict_ways: {ways})",
              file=err)


def main():
    print_bank_ways()

    passed = {}
    for kname, kernel in KERNELS.items():
        results = [
            check(f"{kname} transpose is exact (square 64 x 64)",
                  lambda: check_transpose(kernel, SQUARE)),
            check(f"{kname} transpose is exact (1000 x 1500, 33 x 65, 65 x 33, 1 x 1)",
                  lambda: check_transpose(kernel, AWKWARD)),
            check(f"{kname} transpose writes nothing past the output (33 x 65)",
                  lambda: check_stays_in_bounds(kernel, 33, 65)),
        ]
        passed[kname] = all(results)

    try:
        timings(passed)
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
