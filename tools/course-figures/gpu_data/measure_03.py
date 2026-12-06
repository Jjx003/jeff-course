"""
Measurements quoted in module 03 (warps and occupancy), and the data behind its
measured figure.

Run from a module directory that has the course's requirements.txt, e.g.

    cd courses/gpu-cuda-fundamentals/02-first-kernel
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_03.py

Three experiments:

1. Divergence. Every thread runs one of two dependent chains of arithmetic,
   chosen either by its lane parity (threadIdx.x % 2, so every warp is split)
   or by its warp parity ((threadIdx.x / 32) % 2, so every warp is uniform).
2. Occupancy as the driver computes it: blocks per SM for a few register and
   shared-memory footprints, from cuOccupancyMaxActiveBlocksPerMultiprocessor.
3. Occupancy versus instruction-level parallelism for a streaming copy: the
   number of resident warps per SM is capped with unused dynamic shared memory,
   and each thread copies 1, 2 or 4 independent elements.

With the argument `block32`, runs only a fourth experiment: SAXPY with
32-thread blocks against 64-thread blocks held to the same 16 warps per SM.

Writes gpu_data/03_divergence.json and gpu_data/03_ilp.json, and prints a
summary on stdout. Each point is repeated five times; other work on the GPU
(the desktop, another program) can only slow a run down, so the figure uses
the best of the five and the prose quotes ranges seen across whole runs.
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

import json
from pathlib import Path

import cupy_backends.cuda.api.driver as driver

HERE = Path(__file__).resolve().parent

SRC = r"""
// Two different dependent chains, so the compiler cannot merge them into one
// loop with selected constants: path A is an affine map, path B squares.
__device__ float path_a(float x, int k)
{
    #pragma unroll 8
    for (int j = 0; j < k; ++j) x = fmaf(x, 0.999f, 0.001f);
    return x;
}

__device__ float path_b(float x, int k)
{
    #pragma unroll 8
    for (int j = 0; j < k; ++j) x = fmaf(x, x, -0.25f);
    return x;
}

extern "C" __global__ void all_a(float* v, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    v[i] = path_a(v[i], k);
}

extern "C" __global__ void all_b(float* v, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    v[i] = path_b(v[i], k);
}

// Lanes of one warp disagree: even lanes take A, odd lanes take B.
extern "C" __global__ void branch_by_lane(float* v, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = v[i];
    if (threadIdx.x % 2 == 0) x = path_a(x, k);
    else                      x = path_b(x, k);
    v[i] = x;
}

// Whole warps agree: even warps take A, odd warps take B.
extern "C" __global__ void branch_by_warp(float* v, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = v[i];
    if ((threadIdx.x / 32) % 2 == 0) x = path_a(x, k);
    else                             x = path_b(x, k);
    v[i] = x;
}

// Streaming copies. Each block copies ILP * blockDim.x consecutive floats and
// each thread issues ILP independent loads before its first store. The dynamic
// shared memory is never touched: it is there only so that the launch reserves
// it, which caps how many blocks fit on an SM at once.
extern "C" __global__ void copy_ilp1(const float* in, float* out, int n)
{
    extern __shared__ float unused[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i];
}

extern "C" __global__ void copy_ilp2(const float* in, float* out, int n)
{
    extern __shared__ float unused[];
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x, s = blockDim.x;
    float a = in[i], b = in[i + s];                   // two loads in flight
    out[i] = a; out[i + s] = b;
}

extern "C" __global__ void copy_ilp4(const float* in, float* out, int n)
{
    extern __shared__ float unused[];
    int i = blockIdx.x * blockDim.x * 4 + threadIdx.x, s = blockDim.x;
    float a = in[i], b = in[i + s], c = in[i + 2 * s], d = in[i + 3 * s];  // four
    out[i] = a; out[i + s] = b; out[i + 2 * s] = c; out[i + 3 * s] = d;
}

// SAXPY from module 2, with optional unused dynamic shared memory.
extern "C" __global__ void saxpy_smem(int n, float a, const float* x, float* y)
{
    extern __shared__ float unused[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// For the occupancy table: a kernel whose register count is pinned by
// --maxrregcount at compile time.
extern "C" __global__ void heavy(const float* x, float* y, int n)
{
    float acc[96];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 96; ++k) acc[k] = x[(i + k * 977) % n];
    for (int r = 0; r < 50; ++r) {
        #pragma unroll
        for (int k = 0; k < 96; ++k) acc[k] = acc[k] * acc[(k + 1) % 96] + 1.0f;
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 96; ++k) s += acc[k];
    if (i < n) y[i] = s;
}
"""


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


def blocks_per_sm(kernel, threads, smem=0):
    return driver.occupancyMaxActiveBlocksPerMultiprocessor(kernel.kernel.ptr, threads, smem)


def divergence(mod, sms, repeats=5):
    threads, k = 256, 2048
    blocks = sms * 4 * 16
    n = blocks * threads
    base = cp.asarray(np.random.default_rng(0).uniform(0.1, 0.9, n).astype(np.float32))
    v = cp.empty_like(base)
    out = {}
    for name in ("all_a", "all_b", "branch_by_warp", "branch_by_lane"):
        f = mod.get_function(name)

        def launch():
            f((blocks,), (threads,), (v, np.int32(k)))

        v[...] = base
        out[name] = [gpu_time(launch, reps=10) * 1e3 for _ in range(repeats)]  # ms
    return {"threads": threads, "blocks": blocks, "k": k, "ms": out}


def occupancy_table():
    rows = []
    for regs in (32, 64, 72, 73, 96, 128):
        m = cp.RawModule(code=SRC, options=(f"--maxrregcount={regs}",))
        f = m.get_function("heavy")
        for threads, smem in ((256, 0), (128, 0), (128, 12 * 1024)):
            b = blocks_per_sm(f, threads, smem)
            rows.append({"regs": f.num_regs, "threads": threads, "smem": smem,
                         "blocks": b, "warps": b * threads // 32,
                         "spill_bytes": f.local_size_bytes,
                         "max_block": f.max_threads_per_block})
    m = cp.RawModule(code=SRC)
    f = m.get_function("copy_ilp1")
    for threads, smem in ((32, 0), (64, 0), (256, 0), (256, 48 * 1024), (256, 16 * 1024),
                          (128, 21760), (128, 21761)):
        b = blocks_per_sm(f, threads, smem)
        rows.append({"regs": f.num_regs, "threads": threads, "smem": smem,
                     "blocks": b, "warps": b * threads // 32})
    return rows


def ilp(mod, sms, repeats=5):
    n = 1 << 26                     # 64M floats = 256 MB per array
    x = cp.ones(n, dtype=cp.float32)
    y = cp.empty_like(x)
    threads = 128                   # 4 warps per block
    # Unused dynamic shared memory that caps blocks per SM at 1, 2, 4; at 8
    # blocks of 128 threads the 1,024-thread limit binds on its own.
    caps = {1: 48 * 1024, 2: 32 * 1024, 4: 16 * 1024, 8: 0}
    series = {}
    for ilp_n in (1, 2, 4):
        f = mod.get_function(f"copy_ilp{ilp_n}")
        assert n % (ilp_n * threads) == 0
        blocks = n // (ilp_n * threads)
        pts = []
        for bps, smem in caps.items():
            resident = blocks_per_sm(f, threads, smem)
            assert resident == bps, (ilp_n, bps, resident)
            y[...] = 0

            def launch():
                f((blocks,), (threads,), (x, y, np.int32(n)), shared_mem=smem)

            gbps = [2 * 4 * n / gpu_time(launch) / 1e9 for _ in range(repeats)]
            ok = bool((y == 1).all())
            pts.append({"warps_per_sm": bps * threads // 32, "gbps": gbps, "correct": ok})
        series[str(ilp_n)] = pts
    ok = all(p["correct"] for pts in series.values() for p in pts)
    t_copy = [gpu_time(lambda: y.__setitem__(slice(None), x)) for _ in range(repeats)]
    return {"threads": threads, "n": n, "series": series, "correct": ok,
            "plain_copy_gbps": [2 * 4 * n / t / 1e9 for t in t_copy]}


def block32(mod, repeats=3):
    """SAXPY with 32-thread blocks against 64-thread blocks held to the same
    16 warps per SM, to separate the occupancy limit from per-block cost."""
    n = 1 << 26
    x = cp.ones(n, dtype=cp.float32)
    y = cp.ones(n, dtype=cp.float32)
    f = mod.get_function("saxpy_smem")
    rows = []
    for threads, smem in ((32, 0), (64, 8 * 1024), (64, 0), (256, 0)):
        warps = blocks_per_sm(f, threads, smem) * threads // 32
        blocks = (n + threads - 1) // threads

        def launch():
            f((blocks,), (threads,), (np.int32(n), np.float32(0.5), x, y), shared_mem=smem)

        gbps = [12 * n / gpu_time(launch) / 1e9 for _ in range(repeats)]
        rows.append({"threads": threads, "smem": smem, "warps_per_sm": warps, "gbps": gbps})
    return rows


def main():
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode()
    sms = props["multiProcessorCount"]
    mod = cp.RawModule(code=SRC)
    print(f"device: {name}, {sms} SMs")

    for name_k in ("all_a", "branch_by_lane", "copy_ilp1", "copy_ilp4"):
        print(f"  {name_k}: {mod.get_function(name_k).num_regs} registers/thread")

    if "block32" in sys.argv[1:]:          # only the 32-thread-block experiment
        for r in block32(mod):
            print(f"  saxpy, {r['threads']:3d}-thread blocks, {r['smem']:5d} B unused shared,"
                  f" {r['warps_per_sm']:2d} warps/SM: "
                  + ", ".join(f"{g:.0f}" for g in r["gbps"]) + " GB/s")
        return

    div = divergence(mod, sms)
    ms = {k: float(np.median(v)) for k, v in div["ms"].items()}
    print("\ndivergence (ms, 5 repeats):")
    for k, v in div["ms"].items():
        print(f"  {k:15s} " + "  ".join(f"{t:.3f}" for t in v))
    print(f"  lane/warp ratio: {ms['branch_by_lane'] / ms['branch_by_warp']:.2f}   "
          f"lane vs (A + B): {ms['branch_by_lane'] / (ms['all_a'] + ms['all_b']):.2f}")

    print("\noccupancy (driver API):")
    occ = occupancy_table()
    for r in occ:
        print(f"  regs={r['regs']:3d} threads={r['threads']:4d} smem={r['smem']:6d}"
              f" -> {r['blocks']:2d} blocks/SM, {r['warps']:2d} warps/SM"
              + (f"  (spill {r['spill_bytes']} B, max block {r['max_block']})"
                 if "spill_bytes" in r else ""))

    res = ilp(mod, sms)
    print(f"\ncopy: warps/SM vs loads in flight per thread (GB/s), correct={res['correct']}")
    for k, pts in res["series"].items():
        print(f"  {k} per thread: " + "   ".join(
            f"{p['warps_per_sm']:2d}w: {min(p['gbps']):.0f}-{max(p['gbps']):.0f}" for p in pts))
    print("  plain copy: " + ", ".join(f"{g:.0f}" for g in res["plain_copy_gbps"]))

    (HERE / "03_divergence.json").write_text(json.dumps(
        {"device": name, **div}, indent=1), encoding="utf-8")
    (HERE / "03_ilp.json").write_text(json.dumps(
        {"device": name, **res}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
