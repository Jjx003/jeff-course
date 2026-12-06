"""Measure the numbers behind module 05's figures (memory coalescing).

Run on a GPU, from the module directory so uv picks up its requirements:

    cd courses/gpu-cuda-fundamentals/05-memory-coalescing
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_05.py

Writes gpu_data/05_stride_sweep.json: the strided-gather bandwidth for
strides 1..32 (median, min and max over several sweeps), the plain-copy
bandwidth the models scale from, and the 2D mapping and alignment timings.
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
extern "C" __global__
void gather_strided(const float* in, float* out, int n, int s)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[(i * s) % n];
}
extern "C" __global__
void add_bias(const float* x, const float* bias, float* out, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) { int k = row * cols + col; out[k] = x[k] + bias[col]; }
}
extern "C" __global__
void add_bias_x_is_row(const float* x, const float* bias, float* out, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) { int k = row * cols + col; out[k] = x[k] + bias[col]; }
}
extern "C" __global__
void copy_offset(const float* in, float* out, int n, int offset)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i + offset];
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
    mod = cp.RawModule(code=SRC)
    gather = mod.get_function("gather_strided")
    good = mod.get_function("add_bias")
    bad = mod.get_function("add_bias_x_is_row")
    off = mod.get_function("copy_offset")

    n = 1 << 25
    x = cp.ones(n + 32, dtype=cp.float32)
    out = cp.empty(n, dtype=cp.float32)
    blocks = (n + 255) // 256
    sweeps = 5
    copy, rows = [], {s: [] for s in range(1, 33)}
    for _ in range(sweeps):
        t = gpu_time(lambda: out.__setitem__(slice(None), x[:n]))
        copy.append(8 * n / t / 1e9)
        for s in range(1, 33):
            t = gpu_time(lambda: gather((blocks,), (256,), (x, out, np.int32(n), np.int32(s))))
            rows[s].append(8 * n / t / 1e9)

    r, c = 8192, 8192
    xm = cp.ones(r * c, dtype=cp.float32)
    bias = cp.ones(c, dtype=cp.float32)
    om = cp.empty_like(xm)
    t_good = [gpu_time(lambda: good(((c + 31) // 32, (r + 7) // 8), (32, 8),
                                    (xm, bias, om, np.int32(r), np.int32(c)))) for _ in range(3)]
    t_bad = [gpu_time(lambda: bad(((r + 31) // 32, (c + 7) // 8), (32, 8),
                                  (xm, bias, om, np.int32(r), np.int32(c)))) for _ in range(3)]
    t_off = {k: [gpu_time(lambda: off((blocks,), (256,), (x, out, np.int32(n), np.int32(k))))
                 for _ in range(3)] for k in (0, 1)}

    data = {
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "n": n,
        "sweeps": sweeps,
        "copy_gbps": [round(v, 1) for v in copy],
        "stride": list(range(1, 33)),
        "gather_median": [round(float(np.median(rows[s])), 1) for s in range(1, 33)],
        "gather_min": [round(min(rows[s]), 1) for s in range(1, 33)],
        "gather_max": [round(max(rows[s]), 1) for s in range(1, 33)],
        "add_bias_x_is_col_gbps": [round(8 * r * c / t / 1e9, 1) for t in t_good],
        "add_bias_x_is_row_gbps": [round(8 * r * c / t / 1e9, 1) for t in t_bad],
        "copy_offset_gbps": {str(k): [round(8 * n / t / 1e9, 1) for t in v] for k, v in t_off.items()},
    }
    path = Path(__file__).resolve().parent / "05_stride_sweep.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in data.items() if k not in ("gather_min", "gather_max")}))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
