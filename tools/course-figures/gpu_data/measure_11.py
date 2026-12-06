"""
Measure every course kernel for module 11's roofline, on the GPU at hand.

Self-contained: it carries its own simple versions of the kernels from
modules 2, 5, 6, 8, 9 and 10, so it does not depend on any lab file (the unfused softmax is module 9's
five CuPy operations). For
each kernel it records the time, the FLOPs it performs and the *ideal* DRAM
bytes (every input read once, every output written once), and writes
gpu_data/11_roofline.json, which gpu_figures_11.py plots.

Run it the way the labs run (any coding module's requirements.txt works):

    cd courses/gpu-cuda-fundamentals/10-tiled-matmul
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_11.py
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
import statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent / "11_roofline.json"
TRIALS = 5

SRC = r"""
#define TILE 16
#define ROW 4096            // softmax row length
#define PER (ROW / 256)     // softmax elements per thread (256 threads per row)

extern "C" __global__
void saxpy(int n, float a, const float* x, float* y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

extern "C" __global__
void gather(const float* in, float* out, int n, int s)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[(i * s) % n];
}

extern "C" __global__
void transpose_naive(const float* in, float* out, int n)
{
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        out[x * n + (y + j)] = in[(y + j) * n + x];
}

extern "C" __global__
void transpose_tiled(const float* in, float* out, int n)
{
    __shared__ float t[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        t[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        out[(y + j) * n + x] = t[threadIdx.x][threadIdx.y + j];
}

__device__ float warp_sum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ float warp_max(float v)
{
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}

// Sum of n floats: grid-stride accumulate, warp shuffle, one atomic per block.
extern "C" __global__
void reduce_sum(const float* x, float* out, int n)
{
    __shared__ float part[32];
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        v += x[i];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) atomicAdd(out, v);
    }
}

// Block-wide max or sum over 256 threads; every thread gets the result.
__device__ float block_reduce(float v, bool is_max)
{
    __shared__ float part[8];
    __shared__ float result;
    v = is_max ? warp_max(v) : warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < 8 ? part[threadIdx.x] : (is_max ? __int_as_float(0xff800000) : 0.0f);
        v = is_max ? warp_max(v) : warp_sum(v);
        if (threadIdx.x == 0) result = v;
    }
    __syncthreads();
    float r = result;
    __syncthreads();
    return r;
}

// Fused softmax: one block per row, the row held in registers, one read and
// one write per element.
extern "C" __global__
void softmax_fused(const float* x, float* y)
{
    const float* xr = x + (long long)blockIdx.x * ROW;
    float* yr = y + (long long)blockIdx.x * ROW;
    float v[PER];
    float m = __int_as_float(0xff800000);
    for (int j = 0; j < PER; ++j) { v[j] = xr[threadIdx.x + j * 256]; m = fmaxf(m, v[j]); }
    m = block_reduce(m, true);
    float s = 0.0f;
    for (int j = 0; j < PER; ++j) { v[j] = __expf(v[j] - m); s += v[j]; }
    s = block_reduce(s, false);
    float inv = 1.0f / s;
    for (int j = 0; j < PER; ++j) yr[threadIdx.x + j * 256] = v[j] * inv;
}

extern "C" __global__
void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

extern "C" __global__
void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + tx, b_row = t * TILE + ty;
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
"""

MOD = cp.RawModule(code=SRC)
K = {name: MOD.get_function(name) for name in (
    "saxpy", "gather", "transpose_naive", "transpose_tiled", "reduce_sum",
    "softmax_fused",
    "matmul_naive", "matmul_tiled")}


def gpu_time(fn, reps=20):
    """Average seconds per call of fn, timed on the GPU with events."""
    fn()
    cp.cuda.Device().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / reps / 1e3


def median_time(fn, reps):
    return statistics.median(gpu_time(fn, reps) for _ in range(TRIALS))


def cdiv(a, b):
    return (a + b - 1) // b


def rand(*shape, seed=0):
    return cp.asarray(np.random.default_rng(seed).standard_normal(shape).astype(np.float32))


results = []


def record(name, module, t, flops, ideal_bytes, **extra):
    row = dict(name=name, module=module, time_s=t, flops=flops, ideal_bytes=ideal_bytes,
               gflops=flops / t / 1e9, ideal_gbps=ideal_bytes / t / 1e9, **extra)
    if flops:
        row["intensity"] = flops / ideal_bytes
    results.append(row)
    ai = f"{row['intensity']:8.3f}" if flops else "     n/a"
    print(f"{name:34s} {t * 1e3:9.3f} ms  {row['gflops']:8.1f} GFLOP/s  "
          f"{row['ideal_gbps']:6.0f} GB/s ideal  AI {ai}", file=sys.stderr)


def main():
    props = cp.cuda.runtime.getDeviceProperties(0)
    sms = props["multiProcessorCount"]
    print(f"device: {props['name'].decode()}", file=sys.stderr)

    # warm the clocks
    A = rand(2048, 2048)
    C = cp.empty_like(A)
    for _ in range(40):
        K["matmul_tiled"]((128, 128), (16, 16), (A, A, C, np.int32(2048), np.int32(2048), np.int32(2048)))
    cp.cuda.Device().synchronize()
    del A, C

    # Device copy: the practical bandwidth ceiling.
    n = 1 << 26
    x = cp.ones(n, cp.float32)
    y = cp.empty_like(x)
    t = median_time(lambda: y.__setitem__(slice(None), x), 20)
    record("device copy", "ceiling", t, 0, 8 * n)

    # 02 SAXPY: 2 FLOP, 12 bytes per element.
    t = median_time(lambda: K["saxpy"]((cdiv(n, 256),), (256,),
                                       (np.int32(n), np.float32(0.5), x, y)), 20)
    record("SAXPY", "02", t, 2 * n, 12 * n)
    del x, y

    # 05 strided gather: no FLOPs; useful bytes = one read + one write each.
    m = 1 << 25
    x = cp.ones(m, cp.float32)
    y = cp.empty_like(x)
    for s in (1, 8, 32):
        t = median_time(lambda: K["gather"]((cdiv(m, 256),), (256,),
                                            (x, y, np.int32(m), np.int32(s))), 10)
        record(f"strided gather, stride {s}", "05", t, 0, 8 * m, stride=s)
    del x, y

    # 06 transpose, n x n: no FLOPs, 8 bytes per element.
    nt = 4096
    a = rand(nt, nt)
    b = cp.empty_like(a)
    grid, block = (nt // 32, nt // 32), (32, 8)
    t = median_time(lambda: K["transpose_naive"](grid, block, (a, b, np.int32(nt))), 20)
    record("transpose, naive", "06", t, 0, 8 * nt * nt)
    t = median_time(lambda: K["transpose_tiled"](grid, block, (a, b, np.int32(nt))), 20)
    assert cp.array_equal(b, a.T)
    record("transpose, tiled + padded", "06", t, 0, 8 * nt * nt)
    del a, b

    # 08 reduction: n - 1 adds (call it n), 4 bytes per element.
    x = rand(n)
    out = cp.zeros(1, cp.float32)
    blocks = 32 * sms

    def red():
        out.fill(0)
        K["reduce_sum"]((blocks,), (256,), (x, out, np.int32(n)))
    t = median_time(red, 20)
    ok = abs(float(out.get()[0]) - float(cp.sum(x))) < 1e-3 * n ** 0.5
    record("reduction (sum)", "08", t, n, 4 * n, correct=bool(ok))
    del x

    # 09 softmax, rows x 4096. Count 5 operations per element: a compare for
    # the max, a subtract, an exp, an add for the sum, a multiply to normalize.
    rows, cols = 8192, 4096
    x = rand(rows, cols)
    y = cp.empty_like(x)
    el = rows * cols
    t = median_time(lambda: K["softmax_fused"]((rows,), (256,), (x, y)), 20)
    ref = cp.exp(x - x.max(axis=1, keepdims=True))
    ref /= ref.sum(axis=1, keepdims=True)
    ok_f = bool(cp.allclose(y, ref, rtol=1e-4, atol=1e-7))
    record("softmax, fused", "09", t, 5 * el, 8 * el, correct=ok_f)

    # Unfused, exactly as module 9 counts it: five CuPy operations, each its
    # own kernel. max reads x (4 B); x - m reads x, writes t (8); exp reads t,
    # writes e (8); sum reads e (4); e / s reads e, writes y (8): 32 B/element.
    def unfused():
        m_ = x.max(axis=1, keepdims=True)
        e_ = cp.exp(x - m_)
        return e_ / e_.sum(axis=1, keepdims=True)
    t = median_time(unfused, 20)
    ok_u = bool(cp.allclose(unfused(), ref, rtol=1e-4, atol=1e-7))
    record("softmax, unfused (5 CuPy ops)", "09", t, 5 * el, 32 * el, correct=ok_u)
    del x, y, ref

    # 10 matmul, n x n: 2 n^3 FLOP; ideal bytes read A and B once, write C once.
    for nm in (2048,):
        A, B = rand(nm, nm, seed=1), rand(nm, nm, seed=2)
        C = cp.empty_like(A)
        g = cdiv(nm, 16)
        args = (A, B, C, np.int32(nm), np.int32(nm), np.int32(nm))
        fl, by = 2 * nm ** 3, 12 * nm * nm
        t = median_time(lambda: K["matmul_naive"]((g, g), (16, 16), args), 5)
        # load_intensity: FLOP per byte of load instructions (module 10's model)
        record(f"matmul naive, n={nm}", "10", t, fl, by, load_intensity=0.25)
        t = median_time(lambda: K["matmul_tiled"]((g, g), (16, 16), args), 5)
        record(f"matmul tiled 16, n={nm}", "10", t, fl, by, load_intensity=4.0)

    # cuBLAS, measured separately on the reference card (not downloaded here).
    for nm, tf in ((1024, 3.5), (4096, 6.2)):
        fl, by = 2 * nm ** 3, 12 * nm * nm
        results.append(dict(name=f"cuBLAS SGEMM, n={nm}", module="reference", time_s=fl / (tf * 1e12),
                            flops=fl, ideal_bytes=by, gflops=tf * 1e3,
                            ideal_gbps=by * tf * 1e3 / fl, intensity=fl / by, reference=True))

    OUT.write_text(json.dumps(dict(
        device=props["name"].decode(), peak_gflops=9100, peak_gbps=448,
        results=results), indent=1), encoding="utf-8")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
