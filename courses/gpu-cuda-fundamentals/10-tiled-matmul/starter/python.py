"""
Matrix multiply two ways: one thread per output reading straight from global
memory, then the shared-memory tiled version that reuses every loaded value
TILE times.

C = A @ B in float32, all three matrices row-major: A is M x K, B is K x N,
C is M x N. The kernels are CUDA C++ in the SRC string below, compiled at
runtime by NVRTC through CuPy.

Graded output goes to stdout: exact integers from the launch-configuration
and traffic helpers, the arithmetic intensity they imply, and one True/False
line per correctness check, identical on any NVIDIA GPU. Timings and GFLOP/s
go to stderr, which is not graded.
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

TILE = 16                     # tile edge; blocks are TILE x TILE threads
EPS32 = 2.0 ** -23            # float32 machine epsilon
REFERENCE_PEAK_TFLOPS = 9.1   # FP32 peak of the reference RTX 2070 SUPER
REFERENCE_COPY_GBPS = 360     # a plain device copy on the reference card
# cuBLAS SGEMM on the reference card, measured with the cuBLAS library
# installed separately (this lab does not download it).
REFERENCE_CUBLAS_TFLOPS = {1024: 3.5, 4096: 6.2}

SRC = r"""
#define TILE 16

// One thread per element of C. threadIdx.x runs along a ROW of C (it picks
// the column), so consecutive threads of a warp read neighbouring floats of
// B and write neighbouring floats of C: coalesced.
extern "C" __global__
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K)
{
    // TODO 1: this thread's row of C comes from the y coordinates
    // (blockIdx.y, blockDim.y, threadIdx.y) and its column from the x ones.
    // Skip threads outside the M x N matrix. Otherwise accumulate the dot
    // product of row `row` of A with column `col` of B in a float, then
    // store it. Row-major: element (r, c) of a matrix with W columns is at
    // r * W + c, and A has K columns, B and C have N.
}

// Shared-memory tiling. A block of TILE x TILE threads owns one TILE x TILE
// tile of C. It walks along K one tile at a time: all threads cooperatively
// copy a tile of A and a tile of B into shared memory, wait, then each thread
// does TILE multiply-adds out of shared memory, and waits again.
extern "C" __global__
void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K)
{
    // TODO 2: declare two __shared__ float [TILE][TILE] arrays, one for a
    // tile of A and one for a tile of B. Compute this thread's row and col of
    // C as in TODO 1 (blockDim is TILE in both directions).
    //
    // Loop over the ceil(K / TILE) tiles along K. In step t:
    //   - thread (ty, tx) copies A[row][t*TILE + tx] into the A tile at
    //     [ty][tx], and B[t*TILE + ty][col] into the B tile at [ty][tx].
    //     Any element outside A or B becomes 0.0f instead: M, N and K need
    //     not be multiples of TILE.
    //   - __syncthreads(), so no thread reads a tile before it is complete.
    //   - accumulate TILE products out of shared memory: A tile row ty,
    //     B tile column tx.
    //   - __syncthreads() again, so no thread overwrites a tile in step t+1
    //     while another is still reading it in step t.
    // Every thread must reach every __syncthreads(): do not return early.
    // Finally, threads inside C store their sum.
}

// Given, for the timings only: the naive kernel with the thread mapping
// flipped, so threadIdx.x runs DOWN a column of C. Same arithmetic, same
// answers, different memory access pattern.
extern "C" __global__
void matmul_naive_xrow(const float* A, const float* B, float* C, int M, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}
"""

MOD = cp.RawModule(code=SRC)
matmul_naive = MOD.get_function("matmul_naive")
matmul_tiled = MOD.get_function("matmul_tiled")
matmul_naive_xrow = MOD.get_function("matmul_naive_xrow")


def ceil_div(n: int, b: int) -> int:
    """The number of blocks of b threads needed to give n elements one thread each."""
    return (n + b - 1) // b


def grid_for(M: int, N: int, tile: int) -> tuple[int, int]:
    """Blocks of tile x tile threads needed to cover an M x N matrix C.

    Returns (blocks along x, blocks along y), with x running along a row of C
    (across its N columns) and y down a column (across its M rows).
    """
    # TODO 3: use ceil_div. Which dimension of C does x cover?
    raise NotImplementedError("TODO 3: grid_for")


def global_loads(M: int, N: int, K: int, tile: int) -> int:
    """Floats read from global memory by the kernels in this lab.

    tile == 1 means the naive kernel. Otherwise it is the tiled kernel with
    that tile edge, counting only loads that actually touch memory (the
    zero-filled out-of-range tile slots do not).
    """
    # TODO 4: an exact integer. For the tiled kernel, ask how many blocks
    # load each element of A, and how many load each element of B. Check
    # that your formula gives 2*M*N*K when tile == 1.
    raise NotImplementedError("TODO 4: global_loads")


def arithmetic_intensity(M: int, N: int, K: int, tile: int) -> float:
    """FLOPs per byte of global-memory loads, for the same kernels."""
    # TODO 5: count the FLOPs of the whole product (a multiply-add is 2),
    # and the bytes of the loads counted by global_loads.
    raise NotImplementedError("TODO 5: arithmetic_intensity")


# ----------------------------------------------------------------------------
# Harness: nothing below needs editing.
# ----------------------------------------------------------------------------

SHAPES = [(1, 1, 1), (17, 33, 9), (64, 1, 64), (128, 128, 128), (300, 500, 257)]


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


def launch(kernel, A, B, C, M, N, K):
    """Launch one of the learner's kernels with TILE x TILE blocks."""
    gx, gy = grid_for(M, N, TILE)
    kernel((gx, gy), (TILE, TILE), (A, B, C, np.int32(M), np.int32(N), np.int32(K)))


def host_matrices(M, N, K, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((M, K)).astype(np.float32),
            rng.standard_normal((K, N)).astype(np.float32))


def close_to_numpy(got, Ah, Bh):
    """Compare a float32 GPU product to an exact-enough float64 one.

    Summing K float32 products in order can drift from the exact answer by at
    most about K * eps * sum_k |A[i,k] * B[k,j]| (the standard error bound for
    a dot product), so that is the tolerance, entry by entry. A missing or
    stale term is of size |A[i,k] * B[k,j]| itself, far outside it.
    """
    A64, B64 = Ah.astype(np.float64), Bh.astype(np.float64)
    ref = A64 @ B64                            # numpy on the CPU, not cuBLAS
    bound = (Ah.shape[1] + 2) * EPS32 * (np.abs(A64) @ np.abs(B64)) + 1e-30
    return bool(np.all(np.abs(got.astype(np.float64) - ref) <= bound))


def check_matches_numpy(kernel, M, N, K, seed=0):
    Ah, Bh = host_matrices(M, N, K, seed)
    A, B = cp.asarray(Ah), cp.asarray(Bh)
    C = cp.full((M, N), np.nan, dtype=cp.float32)   # unwritten entries stay NaN
    launch(kernel, A, B, C, M, N, K)
    return close_to_numpy(C.get(), Ah, Bh)


def check_stays_in_bounds(kernel, M, N, K, seed=1):
    # C is the first M*N floats of a larger buffer; a thread that writes
    # outside C lands in the guard after it.
    guard = 4096
    Ah, Bh = host_matrices(M, N, K, seed)
    A, B = cp.asarray(Ah), cp.asarray(Bh)
    buf = cp.full(M * N + guard, -7.0, dtype=cp.float32)
    launch(kernel, A, B, buf[:M * N], M, N, K)
    return bool((buf[M * N:] == -7.0).all())


def check_repeatable(kernel, n=1024, runs=5, seed=2):
    # A race between threads of a block may corrupt only a few entries, and
    # only on some runs; run a large product several times.
    Ah, Bh = host_matrices(n, n, n, seed)
    A, B = cp.asarray(Ah), cp.asarray(Bh)
    C = cp.empty((n, n), dtype=cp.float32)
    first = None
    for _ in range(runs):
        C.fill(np.nan)
        launch(kernel, A, B, C, n, n, n)
        got = C.get()
        if first is None:
            if not close_to_numpy(got, Ah, Bh):
                return False
            first = got
        elif not np.array_equal(got, first):
            return False
    return True


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def square_args(n, seed=3):
    Ah, Bh = host_matrices(n, n, n, seed)
    C = cp.empty((n, n), dtype=cp.float32)
    return (cp.asarray(Ah), cp.asarray(Bh), C, np.int32(n), np.int32(n), np.int32(n))


def timings(naive_ok, tiled_ok):
    err = sys.stderr
    props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"\n--- timings on {props['name'].decode()} "
          f"({props['multiProcessorCount']} SMs); not graded ---", file=err)

    # Your tiled kernel again, recompiled with a 32 x 32 tile, for comparison.
    tiled32 = None
    if tiled_ok and "#define TILE 16" in SRC:
        try:
            tiled32 = cp.RawModule(code=SRC.replace("#define TILE 16", "#define TILE 32")
                                   ).get_function("matmul_tiled")
            M, N, K = 300, 500, 257
            Ah, Bh = host_matrices(M, N, K, 4)
            C = cp.full((M, N), np.nan, dtype=cp.float32)
            tiled32((ceil_div(N, 32), ceil_div(M, 32)), (32, 32),
                    (cp.asarray(Ah), cp.asarray(Bh), C, np.int32(M), np.int32(N), np.int32(K)))
            if not close_to_numpy(C.get(), Ah, Bh):
                print("(your tiled kernel is wrong with TILE=32; is 16 hard-coded "
                      "somewhere instead of TILE?)", file=err)
                tiled32 = None
        except Exception as exc:
            print(f"(TILE=32 build skipped: {exc})", file=err)

    # About a third of a second of work first. An idle GPU drops its clocks and takes
    # a moment to raise them again, which would shortchange whichever kernel
    # happened to be timed first.
    warm = square_args(2048)
    g = ceil_div(2048, TILE)
    for _ in range(3):
        matmul_naive_xrow((g, g), (TILE, TILE), warm)
    cp.cuda.Device().synchronize()

    rows = [("naive, x along a row of C", matmul_naive, TILE, 5, naive_ok),
            ("naive, x down a column of C", matmul_naive_xrow, TILE, 2, True),
            (f"tiled, TILE={TILE}", matmul_tiled, TILE, 10, tiled_ok),
            ("tiled, TILE=32", tiled32, 32, 10, tiled32 is not None)]
    for n in (1024, 2048):
        args = square_args(n)
        flops = 2 * n ** 3
        print(f"\nn = {n} (square), {flops / 1e9:.1f} GFLOP per product", file=err)
        gf = {}
        for label, kern, block, reps, ok in rows:
            if not ok:
                print(f"  {label:28s}: (not timed until its checks pass)", file=err)
                continue
            grid = ceil_div(n, block)
            t = gpu_time(lambda: kern((grid, grid), (block, block), args), reps=reps)
            gf[label] = flops / t / 1e9
            print(f"  {label:28s}: {t * 1e3:8.2f} ms  {gf[label]:7.0f} GFLOP/s  "
                  f"({100 * gf[label] / (REFERENCE_PEAK_TFLOPS * 1e3):4.1f}% of the "
                  f"reference card's peak)", file=err)
        try:
            for label, tile in (("naive, x along a row of C", 1), (f"tiled, TILE={TILE}", TILE)):
                if label in gf:
                    need = gf[label] / arithmetic_intensity(n, n, n, tile)
                    print(f"  at that rate, with no caching, {label.split(',')[0]} would "
                          f"need {need:,.0f} GB/s from DRAM", file=err)
        except NotImplementedError:
            print("  (finish arithmetic_intensity to see the traffic these rates imply)",
                  file=err)
        if n in REFERENCE_CUBLAS_TFLOPS:
            print(f"  reference card, cuBLAS SGEMM at this n: "
                  f"{REFERENCE_CUBLAS_TFLOPS[n] * 1e3:,.0f} GFLOP/s", file=err)
    print(f"\nreference card: a plain copy ~{REFERENCE_COPY_GBPS} GB/s; cuBLAS SGEMM "
          f"n=4096 {REFERENCE_CUBLAS_TFLOPS[4096]} TFLOP/s; FP32 peak "
          f"{REFERENCE_PEAK_TFLOPS} TFLOP/s", file=err)

    # Lab tab: GFLOP/s against matrix size, for whichever kernels pass.
    series = [(label, kern) for label, kern, ok in
              (("naive GFLOP/s vs n", matmul_naive, naive_ok),
               ("tiled GFLOP/s vs n", matmul_tiled, tiled_ok)) if ok]
    if series:
        viz(t="run", env="matmul")
    for n in (64, 128, 256, 384, 512, 768, 1024, 1536, 2048):
        args = square_args(n)
        g = ceil_div(n, TILE)
        for label, kern in series:
            t = gpu_time(lambda: kern((g, g), (TILE, TILE), args), reps=10)
            viz(t="metric", s=label, x=n, y=round(2 * n ** 3 / t / 1e9, 1))


def main():
    for M, N in ((1, 1), (17, 33), (64, 1), (1000, 1000)):
        try:
            value = grid_for(M, N, TILE)
        except NotImplementedError:
            value = "not implemented"
        print(f"grid for C {M}x{N}, {TILE}x{TILE} blocks: {value}")

    for (M, N, K), tile in (((1024, 1024, 1024), 1), ((1024, 1024, 1024), 16),
                            ((1024, 1024, 1024), 32), ((300, 500, 257), 1),
                            ((300, 500, 257), 16), ((17, 33, 9), 16)):
        try:
            loads = global_loads(M, N, K, tile)
        except NotImplementedError:
            loads = "not implemented"
        try:
            ai = f"{arithmetic_intensity(M, N, K, tile):.3f}"
        except NotImplementedError:
            ai = "not implemented"
        print(f"M={M} N={N} K={K} tile={tile}: global loads {loads}, "
              f"FLOP per byte loaded {ai}")

    naive_ok = True
    for M, N, K in SHAPES:
        naive_ok &= check(f"naive matches numpy ({M}x{K} times {K}x{N})",
                          lambda: check_matches_numpy(matmul_naive, M, N, K))
    naive_ok &= check("naive writes nothing outside C",
                      lambda: check_stays_in_bounds(matmul_naive, 17, 33, 9))
    tiled_ok = True
    for M, N, K in SHAPES:
        tiled_ok &= check(f"tiled matches numpy ({M}x{K} times {K}x{N})",
                          lambda: check_matches_numpy(matmul_tiled, M, N, K))
    tiled_ok &= check("tiled writes nothing outside C",
                      lambda: check_stays_in_bounds(matmul_tiled, 17, 33, 9))
    tiled_ok &= check("tiled gives the same answer on 5 runs (1024x1024)",
                      lambda: check_repeatable(matmul_tiled))

    try:
        timings(naive_ok, tiled_ok)
    except Exception as exc:
        print(f"(timings skipped: {type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
