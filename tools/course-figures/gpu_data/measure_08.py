"""
Measurements quoted in module 08 (parallel reduction), and the data behind its
measured figure.

Run from the module directory, so the course's requirements.txt is used:

    cd courses/gpu-cuda-fundamentals/08-parallel-reduction
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_08.py

It imports the reference solution, so the kernels measured are exactly the
ones the lab grades, and adds a few that the prose compares against:

- Harris's two interleaved-addressing trees (divergent `tid % (2s)`, and the
  strided-index version whose shared-memory accesses bank-conflict);
- a float atomic per element (the compiler cannot merge float atomics);
- the non-atomic `*out += x[i]` race, summing ones;
- the grid-stride kernel over a range of grid sizes (elements per thread).

Every timing is repeated three times; the JSON keeps all three. Writes
gpu_data/08_reduction.json and prints a summary on stdout.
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
LAB = HERE.parents[2] / "courses" / "gpu-cuda-fundamentals" / "08-parallel-reduction" / "solution" / "python.py"

spec = importlib.util.spec_from_file_location("lab08", LAB)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

EXTRA = r"""
#define BLOCK 256

// Harris kernel 1: interleaved addressing, divergent branch.
extern "C" __global__
void reduce_interleaved_divergent(const int* x, int n, int* out)
{
    __shared__ int sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? x[i] : 0;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}

// Harris kernel 2: interleaved addressing, strided index (bank conflicts).
extern "C" __global__
void reduce_interleaved_strided(const int* x, int n, int* out)
{
    __shared__ int sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? x[i] : 0;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        int index = 2 * s * tid;
        if (index < blockDim.x) {
            sdata[index] += sdata[index + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}

extern "C" __global__
void reduce_atomic_f32(const float* x, int n, float* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

extern "C" __global__
void racy_sum(const int* x, int n, int* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *out += x[i];
}
"""
XMOD = cp.RawModule(code=EXTRA)
interleaved_divergent = XMOD.get_function("reduce_interleaved_divergent")
interleaved_strided = XMOD.get_function("reduce_interleaved_strided")
atomic_f32 = XMOD.get_function("reduce_atomic_f32")
racy_sum = XMOD.get_function("racy_sum")

T = lab.THREADS
n = lab.BIG_N
xh = np.random.default_rng(3).integers(-8, 9, n).astype(np.int32)
x = cp.asarray(xh)
xf = cp.asarray(xh.astype(np.float32))
out = cp.zeros(1, dtype=cp.int32)
fout = cp.zeros(1, dtype=cp.float32)
full = lab.ceil_div(n, T)
grid = lab.resident_grid()
ni = np.int32(n)


def rate3(fn):
    return [round(4 * n / lab.gpu_time(fn) / 1e9, 1) for _ in range(3)]


# Correctness of the extra trees, so the comparison is between right answers.
for k in (interleaved_divergent, interleaved_strided):
    assert lab.run_sum(k, x) == int(xh.sum()), k

variants = [
    ("atomic per element (int)", lambda: lab.reduce_atomic((full,), (T,), (x, ni, out))),
    ("atomic, no warp merging", lambda: lab.reduce_atomic_opaque((full,), (T,), (x, ni, out, np.int32(0)))),
    ("atomic per element (float)", lambda: atomic_f32((full,), (T,), (xf, ni, fout))),
    ("tree, interleaved divergent", lambda: interleaved_divergent((full,), (T,), (x, ni, out))),
    ("tree, interleaved strided", lambda: interleaved_strided((full,), (T,), (x, ni, out))),
    ("tree, sequential", lambda: lab.reduce_tree((full,), (T,), (x, ni, out))),
    ("tree + warp shuffle", lambda: lab.reduce_tree_shuffle((full,), (T,), (x, ni, out))),
    ("grid-stride + shuffle", lambda: lab.reduce_grid_stride_i32((grid,), (T,), (x, ni, out))),
    ("cp.sum", lambda: x.sum()),
    ("read-only pass", lambda: lab.read_probe((grid,), (T,), (x, ni, out))),
]
results = {}
for label, fn in variants:
    results[label] = rate3(fn)
    print(f"{label:30s} {results[label]} GB/s")

sweep = []
for blocks in (40, 80, 160, 320, 640, 1280, 2560, 10240, 40960, full):
    r = rate3(lambda: lab.reduce_grid_stride_i32((blocks,), (T,), (x, ni, out)))
    per_thread = n / (blocks * T)
    sweep.append({"blocks": blocks, "elements_per_thread": per_thread, "gbps": r})
    print(f"grid-stride {blocks:7d} blocks ({per_thread:8.1f} per thread): {r} GB/s")

race = []
ones = cp.ones(n, dtype=cp.int32)
for m in (32, 1000, 1 << 20, 1 << 24):
    got = []
    for _ in range(3):
        out.fill(0)
        racy_sum((lab.ceil_div(m, T),), (T,), (ones, np.int32(m), out))
        got.append(int(out.get()[0]))
    race.append({"n": m, "results": got})
    print(f"racy sum of {m} ones: {got}")

# Float run-to-run variation of the grid-stride kernel (atomic order varies).
fh = np.random.default_rng(4).random(1 << 24, dtype=np.float32)
f = cp.asarray(fh)
vals = []
for _ in range(50):
    fout.fill(0)
    lab.reduce_grid_stride_f32((grid,), (T,), (f, np.int32(f.size), fout))
    vals.append(float(fout.get()[0]))
exact = float(fh.astype(np.float64).sum())
fl = {"n": int(f.size), "distinct": len(set(vals)), "min": min(vals), "max": max(vals),
      "exact": exact, "numpy_f32": float(fh.sum()), "cp_sum": float(f.sum().get())}
print(json.dumps(fl))

name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
(HERE / "08_reduction.json").write_text(json.dumps({
    "device": name, "n": n, "variants": results, "grid_sweep": sweep,
    "race": race, "float": fl}, indent=1), encoding="utf-8")
print("wrote 08_reduction.json")
