"""Measurements behind module 12 (streams and the host).

Writes gpu_data/12_*.json, which gpu_figures_12.py plots and which the
module's prose quotes. Needs an NVIDIA GPU; run it the way the labs run:

    bash gpu_run.sh courses/gpu-cuda-fundamentals/02-first-kernel \
        tools/course-figures/gpu_data/measure_12.py

(any lab directory works: only its requirements.txt is used). Progress goes
to stderr; the JSON files are the product.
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
import statistics
import subprocess
import time
from pathlib import Path

import cupyx

HERE = Path(__file__).resolve().parent
MB = 1 << 20


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    log(f"wrote {name}")


def sync():
    cp.cuda.Device().synchronize()


def wall_median(fn, reps):
    """Median wall-clock seconds of fn(), which must itself end synchronized."""
    fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def gpu_time(fn, reps=20):
    fn()
    sync()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / reps / 1e3


SRC = r"""
extern "C" __global__ void empty() {}

// x <- a*x + b, one thread per element: the smallest useful elementwise op.
extern "C" __global__ void step(float* x, int n, float a, float b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b;
}

// The same ten steps fused: one read, ten FMAs in a register, one write.
extern "C" __global__ void step10(float* x, int n, float a, float b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        for (int k = 0; k < 10; ++k) v = a * v + b;
        x[i] = v;
    }
}

// Tunable arithmetic per element, so compute time can be matched to copy time.
extern "C" __global__ void work(const float* x, float* y, int n, int iters)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
        y[i] = v;
    }
}

// Occupy one SM for a fixed number of clock cycles.
extern "C" __global__ void spin(long long cycles)
{
    long long t0 = clock64();
    while (clock64() - t0 < cycles) { }
}
"""

MOD = cp.RawModule(code=SRC)
K_EMPTY = MOD.get_function("empty")
K_STEP = MOD.get_function("step")
K_STEP10 = MOD.get_function("step10")
K_WORK = MOD.get_function("work")
K_SPIN = MOD.get_function("spin")
T = 256


def blocks(n):
    return ((n + T - 1) // T,)


# ---------------------------------------------------------------------------
# 1. The device and its link
# ---------------------------------------------------------------------------

def device_info():
    p = cp.cuda.runtime.getDeviceProperties(0)
    info = {
        "name": p["name"].decode(),
        "asyncEngineCount": int(p["asyncEngineCount"]),
        "concurrentKernels": int(p["concurrentKernels"]),
        "multiProcessorCount": int(p["multiProcessorCount"]),
        "clockRate_kHz": int(p["clockRate"]),
        "driver_version": cp.cuda.runtime.driverGetVersion(),
        "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
        "cupy_version": cp.__version__,
        "default_stream_is_null": cp.cuda.get_current_stream().ptr == 0,
    }
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=pcie.link.gen.max,pcie.link.width.max,"
             "driver_model.current,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        gen, width, model, drv = [s.strip() for s in q.split(",")]
        info.update(pcie_gen=gen, pcie_width=width, driver_model=model, driver=drv)
    except Exception as exc:  # nvidia-smi missing is fine
        info["nvidia_smi_error"] = str(exc)
    # Stream priorities: ask for absurd values and read back what was granted.
    info["priority_greatest"] = cp.cuda.Stream(priority=-100).priority
    info["priority_least"] = cp.cuda.Stream(priority=100).priority
    return info


# ---------------------------------------------------------------------------
# 2. Transfers: size sweep, pageable vs pinned, both directions
# ---------------------------------------------------------------------------

def fit_latency_bandwidth(sizes, times):
    """Fit t = t0 + bytes / B, minimising relative error so that the small
    sizes (which pin t0) count as much as the large ones (which pin B)."""
    s = np.asarray(sizes, float)
    t = np.asarray(times, float)
    A = np.stack([np.ones_like(s), s], axis=1) / t[:, None]
    coef, *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    t0, inv_b = coef
    return {"t0_us": t0 * 1e6, "bandwidth_GBps": 1 / inv_b / 1e9}


def transfers():
    top = 256 * MB
    sizes = [4096 << k for k in range(17)]  # 4 KB .. 256 MB
    pageable = np.empty(top, np.uint8)
    pageable[:] = 1                         # touch every page
    pinned = cupyx.empty_pinned((top,), np.uint8)
    pinned[:] = 1
    dev = cp.empty(top, np.uint8)
    null = cp.cuda.Stream.null

    res = {"sizes": sizes}
    for kind, host in (("pageable", pageable), ("pinned", pinned)):
        for direction in ("h2d", "d2h"):
            times = []
            for n in sizes:
                h, d = host[:n], dev[:n]
                if direction == "h2d":
                    def fn():
                        d.set(h)
                        null.synchronize()
                else:
                    def fn():
                        d.get(out=h)        # blocking=True: returns when done
                reps = max(5, min(400, int(4e8 / n)))
                times.append(wall_median(fn, reps))
            res[f"{kind}_{direction}_s"] = times
            res[f"{kind}_{direction}_fit"] = fit_latency_bandwidth(sizes, times)
            gbps = top / times[-1] / 1e9
            log(f"{kind:8s} {direction}: 256 MB at {gbps:5.2f} GB/s, "
                f"4 KB takes {times[0] * 1e6:6.1f} us, fit {res[f'{kind}_{direction}_fit']}")

    # A host-to-host memcpy of the same size: the extra step a pageable copy pays.
    other = np.empty_like(pageable)
    other[:] = 0
    t = wall_median(lambda: np.copyto(other, pageable), 5)
    res["host_memcpy_GBps"] = top / t / 1e9
    log(f"host memcpy 256 MB: {res['host_memcpy_GBps']:.1f} GB/s")

    # Both directions at once on separate streams (two copy engines at work).
    n = 64 * MB
    pin_b = cupyx.empty_pinned((n,), np.uint8)
    dev_b = cp.empty(n, np.uint8)
    s1 = cp.cuda.Stream(non_blocking=True)
    s2 = cp.cuda.Stream(non_blocking=True)

    def h2d_only():
        dev[:n].set(pinned[:n], stream=s1)
        s1.synchronize()

    def d2h_only():
        dev_b.get(stream=s2, out=pin_b, blocking=False)
        s2.synchronize()

    def both():
        dev[:n].set(pinned[:n], stream=s1)
        dev_b.get(stream=s2, out=pin_b, blocking=False)
        s1.synchronize()
        s2.synchronize()

    t_h, t_d, t_b = (wall_median(f, 9) for f in (h2d_only, d2h_only, both))
    res["bidir"] = {"bytes_each": n, "h2d_s": t_h, "d2h_s": t_d, "both_s": t_b}
    log(f"64 MB each way: h2d {t_h * 1e3:.1f} ms, d2h {t_d * 1e3:.1f} ms, "
        f"both at once {t_b * 1e3:.1f} ms (sum {1e3 * (t_h + t_d):.1f})")

    # What pinning itself costs: page-locking 256 MB versus a plain allocation.
    def pin_alloc():
        ptr = cp.cuda.runtime.hostAlloc(top, 0)
        cp.cuda.runtime.freeHost(ptr)

    def plain_alloc():
        a = np.empty(top, np.uint8)
        a[::4096] = 0                        # touch each page so it exists
        del a

    res["alloc"] = {"pinned_256MB_s": wall_median(pin_alloc, 5),
                    "pageable_256MB_touched_s": wall_median(plain_alloc, 5)}
    log(f"allocate 256 MB: pinned {res['alloc']['pinned_256MB_s'] * 1e3:.1f} ms, "
        f"pageable+touch {res['alloc']['pageable_256MB_touched_s'] * 1e3:.1f} ms")
    return res


# ---------------------------------------------------------------------------
# 3. Streams: copy/compute overlap
# ---------------------------------------------------------------------------

def overlap():
    n = 1 << 26                               # 64M floats = 256 MB each way
    h_in = cupyx.empty_pinned((n,), np.float32)
    h_in[:] = np.linspace(0, 1, n, dtype=np.float32)
    h_out = cupyx.empty_pinned((n,), np.float32)
    d_in = cp.empty(n, np.float32)
    d_out = cp.empty(n, np.float32)
    null = cp.cuda.Stream.null

    # Stage times on their own.
    t_h2d = gpu_time(lambda: d_in.set(h_in), reps=5)
    t_d2h = gpu_time(lambda: d_out.get(out=h_out), reps=5)

    def kernel_time(iters):
        return gpu_time(lambda: K_WORK(blocks(n), (T,), (d_in, d_out, np.int32(n),
                                                          np.int32(iters))), reps=5)

    # Choose the arithmetic so that compute is about as long as one copy:
    # the case where overlap matters most.
    iters = 64
    for _ in range(3):                    # rescale: short loops are partly memory-bound
        iters = max(1, int(round(iters * t_h2d / kernel_time(iters))))
    t_comp = kernel_time(iters)

    # Both copies at once, each on its own stream: what the link really gives
    # when a pipeline asks it to carry both directions together.
    s1 = cp.cuda.Stream(non_blocking=True)
    s2 = cp.cuda.Stream(non_blocking=True)

    def both_copies():
        d_in.set(h_in, stream=s1)
        d_out.get(stream=s2, out=h_out, blocking=False)
        s1.synchronize()
        s2.synchronize()

    t_both = wall_median(both_copies, 5)
    log(f"stages on 256 MB: h2d {t_h2d * 1e3:.1f} ms, compute ({iters} iters) "
        f"{t_comp * 1e3:.1f} ms, d2h {t_d2h * 1e3:.1f} ms")

    def serial():
        d_in.set(h_in)
        K_WORK(blocks(n), (T,), (d_in, d_out, np.int32(n), np.int32(iters)))
        d_out.get(out=h_out)

    t_serial = wall_median(serial, 5)
    ref = h_out.copy()

    def pipelined(n_streams, chunks):
        streams = [cp.cuda.Stream(non_blocking=True) for _ in range(n_streams)]
        # Chunk edges that cover all n elements even when chunks does not divide n.
        edges = [k * n // chunks for k in range(chunks + 1)]

        def run():
            for k in range(chunks):
                s = streams[k % n_streams]
                sl = slice(edges[k], edges[k + 1])
                c = edges[k + 1] - edges[k]
                d_in[sl].set(h_in[sl], stream=s)
                with s:
                    K_WORK(blocks(c), (T,), (d_in[sl], d_out[sl], np.int32(c),
                                             np.int32(iters)))
                d_out[sl].get(stream=s, out=h_out[sl], blocking=False)
            for s in streams:
                s.synchronize()
        return run

    configs = [(1, 8), (2, 8), (3, 3), (3, 6), (3, 12), (3, 24), (4, 16), (4, 64)]
    runs = []
    for ns, ch in configs:
        h_out[:] = 0
        t = wall_median(pipelined(ns, ch), 5)
        ok = bool(np.array_equal(h_out, ref))
        runs.append({"streams": ns, "chunks": ch, "s": t, "correct": ok})
        log(f"  {ns} streams x {ch:2d} chunks: {t * 1e3:6.1f} ms  correct={ok}")

    stages = [t_h2d, t_comp, t_d2h]
    ideal = max(stages)
    res = {"bytes": 4 * n, "iters": iters, "h2d_s": t_h2d, "compute_s": t_comp,
           "d2h_s": t_d2h, "serial_s": t_serial, "sum_s": sum(stages),
           "ideal_s": ideal, "both_copies_s": t_both,
           "ideal_measured_link_s": max(t_both, t_comp), "runs": runs}
    log(f"serial {t_serial * 1e3:.1f} ms (sum of stages {sum(stages) * 1e3:.1f}), "
        f"ideal overlap {ideal * 1e3:.1f} ms; both copies together {t_both * 1e3:.1f} ms")
    return res


# ---------------------------------------------------------------------------
# 4. Launch overhead, fusion and CUDA graphs
# ---------------------------------------------------------------------------

def launch():
    res = {}

    def per_launch_host(count=20000):
        sync()
        t0 = time.perf_counter()
        for _ in range(count):
            K_EMPTY((1,), (1,), ())
        t = time.perf_counter() - t0
        sync()
        return t / count

    res["async_launch_host_us"] = 1e6 * statistics.median(per_launch_host() for _ in range(5))

    def per_launch_gpu(count=20000):
        def fn():
            for _ in range(count):
                K_EMPTY((1,), (1,), ())
        return gpu_time(fn, reps=1) / count

    res["empty_kernel_gpu_throughput_us"] = 1e6 * statistics.median(
        per_launch_gpu() for _ in range(5))

    def roundtrip():
        K_EMPTY((1,), (1,), ())
        sync()

    res["launch_sync_roundtrip_us"] = 1e6 * wall_median(roundtrip, 2000)

    # A 4-byte readback, which is what .item() amounts to.
    x = cp.ones(1024, np.float32)
    res["scalar_readback_us"] = 1e6 * wall_median(lambda: float(x[0]), 2000)

    # CuPy's own array expressions carry Python dispatch on top of the launch.
    res["cupy_inplace_op_host_us"] = 1e6 * statistics.median(
        _host_per_call(lambda: x.__imul__(1.0001), 5000) for _ in range(5))
    res["cupy_new_array_op_host_us"] = 1e6 * statistics.median(
        _host_per_call(lambda: x * 1.0001, 5000) for _ in range(5))

    # Ten small elementwise steps: ten launches, one graph, or one fused kernel.
    chain = []
    s = cp.cuda.Stream(non_blocking=True)
    a, b = np.float32(0.999), np.float32(0.001)
    for n in (1024, 16384, 262144, 1 << 22, 1 << 24):
        y = cp.ones(n, np.float32)
        nn = np.int32(n)

        def ten():
            for _ in range(10):
                K_STEP(blocks(n), (T,), (y, nn, a, b))

        def fused():
            K_STEP10(blocks(n), (T,), (y, nn, a, b))

        with s:
            s.begin_capture()
            ten()
            graph = s.end_capture()

        def graphed():
            graph.launch(stream=s)

        with s:
            reps = 200
            t_ten = gpu_time(ten, reps)
            t_graph = gpu_time(graphed, reps)
            t_fused = gpu_time(fused, reps)
            host_graph = statistics.median(_host_per_call(graphed, 2000) for _ in range(3))
        s.synchronize()
        chain.append({"n": n, "ten_launches_us": t_ten * 1e6, "graph_us": t_graph * 1e6,
                      "fused_us": t_fused * 1e6, "graph_launch_host_us": host_graph * 1e6})
        log(f"  n={n:9d}: 10 launches {t_ten * 1e6:8.1f} us, graph {t_graph * 1e6:8.1f} us, "
            f"fused {t_fused * 1e6:8.1f} us (graph launch host {host_graph * 1e6:.1f} us)")
    res["chain"] = chain

    # A longer graph of empty kernels: per-kernel cost inside a graph.
    with s:
        s.begin_capture()
        for _ in range(100):
            K_EMPTY((1,), (1,), ())
        g100 = s.end_capture()
        t_g100 = gpu_time(lambda: g100.launch(stream=s), reps=100)
    s.synchronize()
    res["graph_100_empty_per_kernel_us"] = t_g100 / 100 * 1e6
    log(f"launch: {json.dumps({k: v for k, v in res.items() if k != 'chain'})}")
    return res


def _host_per_call(fn, count):
    sync()
    t0 = time.perf_counter()
    for _ in range(count):
        fn()
    t = time.perf_counter() - t0
    sync()
    return t / count


# ---------------------------------------------------------------------------
# 5. Synchronization points
# ---------------------------------------------------------------------------

def sync_points():
    res = []
    a, b = np.float32(0.999), np.float32(0.001)
    iters = 1000
    for n in (4096, 1 << 22):
        x = cp.ones(n, np.float32)
        nn = np.int32(n)

        def k():
            K_STEP(blocks(n), (T,), (x, nn, a, b))

        def loop_nosync():
            for _ in range(iters):
                k()
            sync()

        def loop_sync():
            for _ in range(iters):
                k()
                sync()

        def loop_item():
            for _ in range(iters):
                k()
                float(x[0])               # like tensor.item()

        def loop_branch():
            for _ in range(iters):
                k()
                if bool(x[0] > 2.0):      # data-dependent Python control flow
                    break

        kt = gpu_time(k, reps=200)
        row = {"n": n, "kernel_us": kt * 1e6}
        for name, fn in (("nosync", loop_nosync), ("sync", loop_sync),
                         ("item", loop_item), ("branch", loop_branch)):
            row[name + "_us_per_iter"] = wall_median(fn, 5) / iters * 1e6
        res.append(row)
        log(f"  sync points n={n}: {row}")
    return res


# ---------------------------------------------------------------------------
# 6. Default-stream semantics, checked rather than asserted
# ---------------------------------------------------------------------------

def default_stream():
    clock_hz = cp.cuda.runtime.getDeviceProperties(0)["clockRate"] * 1e3
    cycles = np.int64(int(0.05 * clock_hz))  # ~50 ms at the rated clock

    def trial(make):
        other = make()
        sync()
        t0 = time.perf_counter()
        with other:
            K_SPIN((1,), (1,), (cycles,))
        # Now tiny work on the legacy default (null) stream, then wait for it.
        K_EMPTY((1,), (1,), ())
        ev = cp.cuda.Event()
        ev.record(cp.cuda.Stream.null)
        ev.synchronize()
        t_null = time.perf_counter() - t0
        sync()
        t_all = time.perf_counter() - t0
        return {"null_done_ms": t_null * 1e3, "all_done_ms": t_all * 1e3}

    res = {}
    for name, make in (("blocking", lambda: cp.cuda.Stream()),
                       ("non_blocking", lambda: cp.cuda.Stream(non_blocking=True)),
                       ("per_thread_default", lambda: cp.cuda.Stream.ptds)):
        trial(make)
        res[name] = statistics.median(
            [trial(make)["null_done_ms"] for _ in range(5)])
        log(f"  spin on {name} stream, then empty kernel on null stream: "
            f"null stream finished after {res[name]:.1f} ms")
    return res


def main():
    info = device_info()
    log(json.dumps(info))
    dump("12_device.json", info)
    dump("12_transfers.json", transfers())
    dump("12_overlap.json", overlap())
    dump("12_launch.json", launch())
    dump("12_sync.json", sync_points())
    dump("12_default_stream.json", default_stream())


if __name__ == "__main__":
    main()
