"""
Measure module 10's matmul kernels for its GFLOP/s figure.

Imports the module's reference solution (so the figure shows exactly the
kernels the lab builds), times each one as a median over several trials with
the clocks warmed up, and writes gpu_data/10_matmul.json.

    cd courses/gpu-cuda-fundamentals/10-tiled-matmul
    uv run --no-project --python 3.11 --with-requirements requirements.txt \
        python ../../../tools/course-figures/gpu_data/measure_10.py
"""

import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / "courses" / "gpu-cuda-fundamentals" / "10-tiled-matmul" / "solution" / "python.py"

spec = importlib.util.spec_from_file_location("lab10", LAB)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)     # runs the lab's environment plumbing too
cp, np = lab.cp, lab.np

tiled32 = cp.RawModule(code=lab.SRC.replace("#define TILE 16", "#define TILE 32")
                       ).get_function("matmul_tiled")
KERNELS = [
    ("naive, x down a column", lab.matmul_naive_xrow, 16, 2),
    ("naive, x along a row", lab.matmul_naive, 16, 5),
    ("tiled, TILE=16", lab.matmul_tiled, 16, 10),
    ("tiled, TILE=32", tiled32, 32, 10),
]


def main():
    warm = lab.square_args(2048)
    for _ in range(30):
        lab.matmul_tiled((128, 128), (16, 16), warm)
    cp.cuda.Device().synchronize()

    out = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "sizes": {}}
    for n in (1024, 2048):
        args = lab.square_args(n)
        rows = []
        for label, kern, block, reps in KERNELS:
            g = (n + block - 1) // block
            ts = [lab.gpu_time(lambda: kern((g, g), (block, block), args), reps=reps)
                  for _ in range(5)]
            t = statistics.median(ts)
            gf = 2 * n ** 3 / t / 1e9
            rows.append({"label": label, "time_s": t, "gflops": gf,
                         "gflops_min": 2 * n ** 3 / max(ts) / 1e9,
                         "gflops_max": 2 * n ** 3 / min(ts) / 1e9})
            print(f"n={n} {label:24s} {gf:7.0f} GFLOP/s", file=sys.stderr)
        out["sizes"][str(n)] = rows
    out["reference_cublas_gflops"] = {"1024": 3500, "4096": 6200}
    out["peak_gflops"] = 9100
    (HERE / "10_matmul.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote 10_matmul.json", file=sys.stderr)


if __name__ == "__main__":
    main()
