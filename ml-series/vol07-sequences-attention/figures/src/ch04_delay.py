"""Chapter 4: Chapter 3's delayed-recall experiment, rerun with gated cells.

Same task, optimiser, budget and hidden size as figures/src/ch03_delay.py
(32 units, Adam at 3e-3, batch 64, 1,200 updates, gradient-norm clipping at 1),
for a vanilla RNN, an LSTM and a GRU. Both gated cells start with their "keep"
gate biased to sigmoid(2) = 0.88 (forget-gate bias +2 for the LSTM, update-gate
bias -2 for the GRU). Three seeds per (cell, delay), trained side by side.

  ch04_delay.pdf   test accuracy against delay L for the three cells.
Runtime: a few minutes on four CPU cores with --rerun (the long delays dominate);
by default the script replots the cached results in .ch04_delay_results.npz.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import ch04_cells as C  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

DELAYS = [10, 20, 30, 40, 60, 100, 150]
KINDS = ["rnn", "gru", "lstm"]


def job(args):
    kind, L = args
    _, acc, _ = C.train(kind, L, S=3, keep_bias=2.0)
    print(f"{kind:4s} L={L:3d} acc={np.round(acc, 3)}", flush=True)
    return args, acc


def plot(acc):
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 2.55))
    D = np.array(DELAYS)
    style = {"rnn": (lm.GRAY, "vanilla RNN", -1), "gru": (lm.BLUE, "GRU", 0),
             "lstm": (lm.ACCENT, "LSTM", 1)}
    for k in KINDS:
        col, name, off = style[k]
        for s in range(3):
            ax.plot(D + off * 1.6 + (s - 1) * 0.55, acc[k][:, s], "o", ms=3.6, color=col,
                    alpha=0.75, mew=0.4, mec="white", zorder=4)
        ax.plot(D, acc[k].mean(1), color=col, lw=1.6, alpha=0.8, zorder=3)
    ax.axhline(0.5, color=lm.GRAY, lw=0.7, ls=(0, (4, 3)), zorder=0)
    ax.text(146, 0.455, "chance", color=lm.GRAY, fontsize=8, ha="right")
    ax.set_ylim(0.4, 1.06)
    ax.set_xlim(0, 158)
    ax.set_xticks(DELAYS)
    ax.set_xlabel("delay $L$ (steps between the bit and the question)")
    ax.set_ylabel("test accuracy")
    # direct labels
    ax.text(43, 0.715, "vanilla RNN", color=lm.GRAY, fontsize=8.5)
    ax.text(66, 0.94, "LSTM and GRU", color=lm.INK, fontsize=8.5, ha="center")
    lm.annotate(ax, "LSTM", xy=(150, acc["lstm"][-1].mean()), xytext=(118, 0.80),
                color=lm.ACCENT)
    lm.annotate(ax, "GRU", xy=(150, acc["gru"][-1].mean()), xytext=(126, 0.58),
                color=lm.BLUE)
    lm.save(fig, __file__, "ch04_delay")


CACHE = HERE / ".ch04_delay_results.npz"

if __name__ == "__main__" and CACHE.exists() and "--rerun" not in sys.argv:
    # Training takes a few minutes; by default replot the cached results of the
    # last full run (python3 ch04_delay.py --rerun recomputes them).
    d = np.load(CACHE)
    plot({k: d[k] for k in KINDS})
elif __name__ == "__main__":
    jobs = [(k, L) for L in sorted(DELAYS, reverse=True) for k in KINDS]
    with Pool(4) as pool:
        res = dict(pool.map(job, jobs, chunksize=1))
    acc = {k: np.array([res[(k, L)] for L in DELAYS]) for k in KINDS}
    np.savez(HERE / ".ch04_delay_results.npz", delays=DELAYS, **acc)

    plot(acc)
