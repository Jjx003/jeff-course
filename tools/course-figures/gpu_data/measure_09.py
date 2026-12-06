"""
Measurements quoted in module 09 (fused softmax), and the data behind its
measured figure.

Run from the module directory, so the course's requirements.txt is used:

    cd courses/gpu-cuda-fundamentals/09-fused-softmax
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_09.py

It imports the reference solution, so the fused kernel measured is exactly the
one the lab grades, and compares it over a range of row lengths (a 64 MB
matrix each time) with:

- the unfused CuPy version (five kernels);
- an online-softmax kernel: one sweep keeps a running max and a rescaled
  running sum, a second sweep writes, so the row is read twice, not three times;
- a warp-per-row kernel, for the short-row end.

Every timing is repeated three times; the JSON keeps all three. Writes
gpu_data/09_softmax.json and prints a summary on stdout.
"""

# --- Environment plumbing (not course content) -----------------------------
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
    print(f"This script needs an NVIDIA GPU with a recent driver: {exc}", file=sys.stderr)
    sys.exit(1)
import numpy as np
# ---------------------------------------------------------------------------

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / "courses" / "gpu-cuda-fundamentals" / "09-fused-softmax" / "solution" / "python.py"

spec = importlib.util.spec_from_file_location("lab09", LAB)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

EXTRA = r"""
#define BLOCK 256
#define WARPS (BLOCK / 32)
#define FULL_MASK 0xffffffffu
#define NEG_INF __int_as_float(0xff800000)

// Merge two (max, sum-relative-to-that-max) pairs. An empty pair is (-inf, 0).
__device__ void merge(float& m, float& s, float m2, float s2)
{
    float M = fmaxf(m, m2);
    if (M == NEG_INF) return;              // both empty
    s = s * expf(m - M) + s2 * expf(m2 - M);
    m = M;
}

extern "C" __global__
void softmax_online(const float* x, float* y, int rows, int cols)
{
    __shared__ float sm[32], ss[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    float m = NEG_INF, s = 0.0f;           // one sweep: running max, rescaled sum
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = xr[j];
        if (v > m) { s = s * expf(m - v) + 1.0f; m = v; }
        else       { s += expf(v - m); }
    }
    for (int o = 16; o > 0; o >>= 1)
        merge(m, s, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, s, o));
    if (lane == 0) { sm[warp] = m; ss[warp] = s; }
    __syncthreads();
    m = (lane < WARPS) ? sm[lane] : NEG_INF;
    s = (lane < WARPS) ? ss[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1)
        merge(m, s, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, s, o));

    float inv = 1.0f / s;                  // second sweep: write
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        yr[j] = expf(xr[j] - m) * inv;
}

// One warp per row, no shared memory and no __syncthreads.
extern "C" __global__
void softmax_warp_per_row(const float* x, float* y, int rows, int cols)
{
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;               // whole warps leave together
    const float* xr = x + (size_t)row * cols;
    float* yr = y + (size_t)row * cols;
    float m = NEG_INF;
    for (int j = lane; j < cols; j += 32) m = fmaxf(m, xr[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
    float s = 0.0f;
    for (int j = lane; j < cols; j += 32) s += expf(xr[j] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL_MASK, s, o);
    float inv = 1.0f / s;
    for (int j = lane; j < cols; j += 32) yr[j] = expf(xr[j] - m) * inv;
}
"""
XMOD = cp.RawModule(code=EXTRA)
online = XMOD.get_function("softmax_online")
warp_row = XMOD.get_function("softmax_warp_per_row")

T = lab.THREADS
n = lab.TIMING_ELEMENTS


def t3(fn):
    return [round(lab.gpu_time(fn) * 1e3, 4) for _ in range(3)]


src = cp.ones(n, dtype=cp.float32)
dst = cp.empty_like(src)
copy_ms = t3(lambda: dst.__setitem__(slice(None), src))
print(f"copy 64 MB: {copy_ms} ms -> {[round(8 * n / (t / 1e3) / 1e9) for t in copy_ms]} GB/s")

rows_out = []
for cols in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536):
    rows = n // cols
    xh = lab.logits(rows, cols, 1)
    x = cp.asarray(xh)
    y = cp.empty_like(x)
    ri, ci = np.int32(rows), np.int32(cols)
    # correctness of the extra kernels on this shape
    ref = lab.reference(xh[:64])
    online((rows,), (T,), (x, y, ri, ci))
    assert np.allclose(y.get()[:64], ref, rtol=1e-5, atol=1e-12), ("online", cols)
    warp_row((lab.ceil_div(rows, T // 32) if hasattr(lab, "ceil_div") else (rows + 7) // 8,),
             (T,), (x, y, ri, ci))
    assert np.allclose(y.get()[:64], ref, rtol=1e-5, atol=1e-12), ("warp", cols)
    wblocks = (rows + T // 32 - 1) // (T // 32)
    entry = {
        "cols": cols, "rows": rows,
        "unfused_ms": t3(lambda: lab.softmax_unfused(x)),
        "fused_ms": t3(lambda: lab.run_softmax(x, y)),
        "online_ms": t3(lambda: online((rows,), (T,), (x, y, ri, ci))),
        "warp_row_ms": t3(lambda: warp_row((wblocks,), (T,), (x, y, ri, ci))),
    }
    rows_out.append(entry)
    g = lambda ms: round(8 * n / (min(ms) / 1e3) / 1e9)
    print(f"{rows:7d} x {cols:<6d} unfused {g(entry['unfused_ms']):4d}  fused {g(entry['fused_ms']):4d}"
          f"  online {g(entry['online_ms']):4d}  warp/row {g(entry['warp_row_ms']):4d}  GB/s(8B/elem)"
          f"  speedup {min(entry['unfused_ms']) / min(entry['fused_ms']):.1f}x")

name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
(HERE / "09_softmax.json").write_text(json.dumps({
    "device": name, "elements": n, "copy_ms": copy_ms, "shapes": rows_out}, indent=1),
    encoding="utf-8")
print("wrote 09_softmax.json")
