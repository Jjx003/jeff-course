"""Reference-machine numbers quoted in modules 1 and 2.

Measures dependent-load latency at each level of the memory hierarchy (a
pointer chase), device-copy bandwidth, and writes gpu_data/01_reference.json.

Run it the way the labs run (needs an NVIDIA GPU):

    uv run --no-project --python 3.11 --with numpy --with "cupy-cuda12x>=13" \
        --with "nvidia-cuda-runtime-cu12==12.*" --with "nvidia-cuda-nvrtc-cu12==12.*" \
        python tools/course-figures/gpu_data/measure_01.py
"""

import site
import sys
import warnings

_site_packages = site.getsitepackages
site.getsitepackages = lambda: list(dict.fromkeys(
    _site_packages() + [p for p in sys.path if p.endswith("site-packages")]))
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / "01_reference.json"

CHASE = cp.RawKernel(r"""
extern "C" __global__
void chase(const unsigned* next, unsigned start, int steps, unsigned* out, long long* cycles)
{
    unsigned p = start;
    long long t0 = clock64();
    for (int s = 0; s < steps; ++s) p = next[p];   // each load waits for the last
    long long t1 = clock64();
    out[0] = p;
    cycles[0] = t1 - t0;
}
""", "chase")


def latency(nbytes: int, rng) -> dict:
    n = nbytes // 4
    # One element per 128-byte line, visited in a random cycle.
    idx = np.arange(0, n, 32, dtype=np.uint32)
    perm = rng.permutation(idx)
    nxt = np.zeros(n, np.uint32)
    nxt[perm] = np.roll(perm, -1)
    d = cp.asarray(nxt)
    out = cp.zeros(1, cp.uint32)
    cyc = cp.zeros(1, cp.int64)
    steps = 200_000
    args = (d, np.uint32(perm[0]), np.int32(steps), out, cyc)
    CHASE((1,), (1,), args)  # warm-up
    s, e = cp.cuda.Event(), cp.cuda.Event()
    s.record()
    CHASE((1,), (1,), args)
    e.record()
    e.synchronize()
    ns = cp.cuda.get_elapsed_time(s, e) * 1e6 / steps
    return {"bytes": nbytes, "ns_per_load": round(ns, 1),
            "cycles_per_load": round(int(cyc.get()[0]) / steps, 1)}


def copy_bandwidth() -> float:
    n = 64 * 1024 * 1024
    a = cp.ones(n, cp.float32)
    b = cp.empty_like(a)
    b[:] = a
    cp.cuda.Device().synchronize()
    s, e = cp.cuda.Event(), cp.cuda.Event()
    s.record()
    for _ in range(20):
        b[:] = a
    e.record()
    e.synchronize()
    t = cp.cuda.get_elapsed_time(s, e) / 20 / 1e3
    return round(2 * 4 * n / t / 1e9, 1)


def main() -> None:
    rng = np.random.default_rng(0)
    props = cp.cuda.runtime.getDeviceProperties(0)
    result = {
        "device": props["name"].decode(),
        "compute_capability": cp.cuda.Device().compute_capability,
        "sms": props["multiProcessorCount"],
        "latency": [latency(b, rng) for b in (8 << 10, 1 << 20, 256 << 20)],
        "copy_gbps": copy_bandwidth(),
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
