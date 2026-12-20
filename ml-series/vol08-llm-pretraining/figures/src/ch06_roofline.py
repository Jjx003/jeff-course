"""Chapter 6: why decoding is memory-bound, and the latency/throughput trade.

Idealised model of one decoding step for a batch of B sequences, each with
n tokens of context: the step must read every weight once (2N bytes in
16-bit) plus each sequence's KV cache (B n * 0.5 MiB), and do B(2N + 4Ldn)
FLOPs.  Time = max(bytes / bandwidth, FLOPs / peak), no other overheads.
Model shape: LLaMA-7B (N = 6.7e9, L = 32, d = 4096).  Hardware: 312e12
FLOP/s (16-bit dense) and 2.0e12 B/s, the published peak figures of an
NVIDIA A100 80GB; real systems reach only a fraction of both.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
N, L, d = 6.7e9, 32, 4096
PEAK, BW, MEM = 312e12, 2.0e12, 80e9
kv_tok = 2 * L * d * 2


def step(B, n):
    mem = (2 * N + B * n * kv_tok) / BW
    comp = B * (2 * N + 4 * L * d * n) / PEAK
    return mem, comp


B = np.unique(np.round(np.logspace(0, np.log10(1024), 400)).astype(int))
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(wspace=0.34))
ax = axs[0]
mem0, comp0 = step(B, 0)
mem2, comp2 = step(B, 2048)
ax.plot(B, 1e3 * mem0, color=lm.BLUE, ls="--", lw=1.2)
ax.plot(B, 1e3 * comp0, color=lm.CORAL, ls="--", lw=1.2)
ax.plot(B, 1e3 * np.maximum(mem0, comp0), color=A, lw=2.0)
Bstar = PEAK / BW
print("crossover batch (no KV)", Bstar, "weights read ms", 1e3 * 2 * N / BW)
ax.plot(Bstar, 1e3 * 2 * N / BW, "o", color=A, ms=4)
ax.text(1.3, 1e3 * 2 * N / BW * 1.25, "reading the weights", color=lm.BLUE, fontsize=7.2)
ax.text(1.3, 1e3 * comp0[0] * 1.5, "arithmetic", color=lm.CORAL, fontsize=7.2)
ax.annotate(f"$B \\approx {Bstar:.0f}$: compute\nfinally catches up", (Bstar, 1e3 * 2 * N / BW),
            (12, 40), fontsize=7, color=A,
            arrowprops=dict(arrowstyle="-|>", color=A, lw=0.8, shrinkB=3, connectionstyle="arc3,rad=-0.2"))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 1024)
ax.set_ylim(0.03, 100)
ax.set_xlabel("batch size $B$ (sequences decoded together)", labelpad=1)
ax.set_ylabel("time per decoding step (ms)", labelpad=2)
ax.set_title("(a) short contexts: one step, two limits", fontsize=8.5, loc="left")

ax = axs[1]
for n, col, lab in [(0, A, "context $\\approx 0$"), (2048, lm.CORAL, "context 2048")]:
    mem, comp = step(B, n)
    tstep = np.maximum(mem, comp)
    fits = 2 * N + B * n * kv_tok <= MEM
    lat = 1e3 * tstep               # ms per token, as each user sees it
    thr = B / tstep                 # tokens/s for the whole machine
    ax.plot(lat[fits], thr[fits], color=col, lw=1.8)
    for b in ([1, 8, 32, 156, 512] if n == 0 else [1, 8, 32, 62]):
        i = np.searchsorted(B, b)
        if fits[i]:
            ax.plot(lat[i], thr[i], "o", color=col, ms=3)
            if n == 0 and b < 100:
                ax.text(lat[i] * 0.93, thr[i], f"$B$={b}", fontsize=6.6, color=col, va="center", ha="right")
            elif n == 0:
                ax.text(lat[i], thr[i] * 1.25, f"$B$={b}", fontsize=6.6, color=col, va="bottom", ha="center")
            else:
                ax.text(lat[i] * 1.07, thr[i] * 0.85, f"$B$={b}", fontsize=6.6, color=col, va="top")
    j = np.where(fits)[0][-1]
    print(n, "max batch that fits", B[j], "thr", thr[j], "lat ms", lat[j], "B=1 ms", lat[0])
ax.text(8.6, 1.85e4, "context $\\approx 0$", fontsize=7.2, color=A, va="top")
ax.text(17, 4.0e2, "context 2048:\nthe KV cache fills\nmemory at $B$ = 62", fontsize=7.2,
        color=lm.CORAL, va="top")
ax.text(30, 1.0e4, "batching beyond\nthis costs only\nlatency", fontsize=6.8, color="#555555",
        ha="center", va="top")
ax.text(7.8, 3.0e3, "free\nthroughput", fontsize=6.8, color="#555555", ha="left", va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(3, 60)
ax.set_ylim(80, 1e5)
ax.set_xticks([5, 10, 20, 40])
ax.set_xticklabels(["5", "10", "20", "40"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("ms per token, for each user", labelpad=1)
ax.set_ylabel("tokens/s, whole machine", labelpad=2)
ax.set_title("(b) batching buys throughput", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_roofline")
