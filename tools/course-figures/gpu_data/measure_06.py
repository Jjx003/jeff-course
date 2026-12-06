"""Measure the numbers behind module 06's figures (shared-memory transpose).

Run on a GPU, from the module directory so uv picks up its requirements:

    cd courses/gpu-cuda-fundamentals/06-shared-memory-transpose
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_06.py

Writes gpu_data/06_transpose.json: bandwidth of a copy and of the naive,
tiled and padded transposes on an 8192 x 8192 float matrix (3 repeats each),
two variants discussed in the theory page, and the shared-memory probe's time
per read against the word stride.
"""

# --- Environment plumbing (not course content) -----------------------------
import site
import sys
import warnings

_site_packages = site.getsitepackages
site.getsitepackages = lambda: list(dict.fromkeys(
    _site_packages() + [p for p in sys.path if p.endswith("site-packages")]))
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402
# ---------------------------------------------------------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = r"""
#define TILE 32
extern "C" __global__
void copy_tiled_shape(const float* in, float* out, int rows, int cols)
{
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) out[r * cols + c] = in[r * cols + c];
}
extern "C" __global__
void naive(const float* in, float* out, int rows, int cols)
{
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}
// Theory-page variant: threadIdx.x walks down a column of in, so reads are
// strided and writes are coalesced. Launched with the grid transposed.
extern "C" __global__
void naive_write_coalesced(const float* in, float* out, int rows, int cols)
{
    int r = blockIdx.x * TILE + threadIdx.x;
    int c = blockIdx.y * TILE + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}
template <int PAD>
__device__ void tiled_body(const float* in, float* out, int rows, int cols)
{
    __shared__ float tile[TILE][TILE + PAD];
    // Works for blockDim.y = TILE (one element per thread) and for smaller
    // blockDim.y (each thread loops over TILE / blockDim.y rows).
    int c = blockIdx.x * TILE + threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += blockDim.y) {
        int r = blockIdx.y * TILE + j;
        if (r < rows && c < cols) tile[j][threadIdx.x] = in[r * cols + c];
    }
    __syncthreads();
    int oc = blockIdx.y * TILE + threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += blockDim.y) {
        int orow = blockIdx.x * TILE + j;
        if (orow < cols && oc < rows) out[orow * rows + oc] = tile[threadIdx.x][j];
    }
}
extern "C" __global__ void tiled(const float* in, float* out, int rows, int cols)
{ tiled_body<0>(in, out, rows, cols); }
extern "C" __global__ void padded(const float* in, float* out, int rows, int cols)
{ tiled_body<1>(in, out, rows, cols); }

extern "C" __global__
void bank_probe(float* out, int stride, int iters)
{
    __shared__ float s[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s[i] = 0.0f;
    __syncthreads();
    int idx = ((threadIdx.x & 31) * stride) & 2047;
    float acc = 0.0f;
    for (int k = 0; k < iters; ++k) { float v = s[idx]; acc += v; idx += (int)v; }
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
// 64-bit reads: lane reads 8-byte element (lane * stride) mod 1024. Integer
// rather than double, so no FP64 arithmetic (slow on GeForce cards) is timed.
extern "C" __global__
void bank_probe_double(float* out, int stride, int iters)
{
    __shared__ long long s[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = 0;
    __syncthreads();
    int idx = ((threadIdx.x & 31) * stride) & 1023;
    long long acc = 0;
    for (int k = 0; k < iters; ++k) { long long v = s[idx]; acc += v; idx += (int)v; }
    out[blockIdx.x * blockDim.x + threadIdx.x] = (float)acc;
}
"""


def gpu_time(fn, reps=20):
    fn()
    cp.cuda.Device().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / reps / 1e3


def main():
    mod = cp.RawModule(code=SRC, options=("--std=c++14",))
    k = {name: mod.get_function(name) for name in
         ("copy_tiled_shape", "naive", "naive_write_coalesced", "tiled", "padded",
          "bank_probe", "bank_probe_double")}
    rows = cols = 8192
    x = cp.asarray(np.random.default_rng(0).standard_normal(rows * cols).astype(np.float32))
    out = cp.empty_like(x)
    moved = 8 * rows * cols
    grid = ((cols + 31) // 32, (rows + 31) // 32)
    args = (x, out, np.int32(rows), np.int32(cols))

    def rate(fn):
        return [round(moved / gpu_time(fn) / 1e9, 1) for _ in range(3)]

    data = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "shape": [rows, cols]}
    data["copy_cupy"] = rate(lambda: out.__setitem__(slice(None), x))
    data["copy_tiled_shape"] = rate(lambda: k["copy_tiled_shape"](grid, (32, 32), args))
    for name in ("naive", "tiled", "padded"):
        data[name] = rate(lambda: k[name](grid, (32, 32), args))
    data["naive_write_coalesced"] = rate(
        lambda: k["naive_write_coalesced"]((grid[1], grid[0]), (32, 32), args))
    data["tiled_32x8"] = rate(lambda: k["tiled"](grid, (32, 8), args))
    data["padded_32x8"] = rate(lambda: k["padded"](grid, (32, 8), args))

    pout = cp.empty(320 * 256, dtype=cp.float32)
    strides = [1, 0, 2, 3, 4, 8, 16, 32, 33, 34]
    probe = {}
    for s in strides:
        probe[s] = [gpu_time(lambda: k["bank_probe"]((320,), (256,),
                                                     (pout, np.int32(s), np.int32(4096))), 10)
                    for _ in range(3)]
    base = float(np.median(probe[1]))
    data["probe_stride"] = strides
    data["probe_relative"] = [round(float(np.median(probe[s])) / base, 2) for s in strides]
    dprobe = {s: float(np.median([gpu_time(lambda: k["bank_probe_double"](
        (320,), (256,), (pout, np.int32(s), np.int32(4096))), 10) for _ in range(3)]))
        for s in (1, 2, 16)}
    data["probe_double_relative_to_float_stride1"] = {
        str(s): round(v / base, 2) for s, v in dprobe.items()}

    path = Path(__file__).resolve().parent / "06_transpose.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(json.dumps(data))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
