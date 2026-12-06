#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Model Optimization Systems course.

Run with:

    uv run tools/course-figures/model_optimization_figures.py

Figures are written as SVG into `static/courses/model-optimization-systems/`.
The file has two halves. The first is data-driven plots: every number in them is
either computed from a closed-form model stated in the corresponding course
module, or simulated with a fixed seed, so a figure and the module text cannot
drift apart. The second is block diagrams built on `diagramkit`, shared with the
other course figure scripts; they answer "what flows where", which is the
question most of this course actually raises and which a curve cannot answer.

A handful of older conceptual diagrams in the same output directory (the
roofline, the FlashAttention tiling picture, the LoRA merge diagram, the
INT4/NF4 level chart, the protein cost profile) are hand-authored SVG and are
not touched by this script.

Diagrams are checked mechanically as they are written, and any failure prints to
stdout: a label wider than its own box, a label overlapping another label or a
box it does not belong to, a label past the edge of the canvas, and a caption
longer than the band reserved for it. Those are the defects a reader notices
first and an author, having placed every piece deliberately, tends not to.

Set FIG_PREVIEW_DIR to also write PNGs somewhere scratch while iterating.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "model-optimization-systems"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG.

    The band is sized from the caption's own line count, so a longer caption
    pushes the plot up instead of landing on top of the x-axis label.
    """
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    # A Diagram places its axes itself; tight_layout cannot lay out an
    # equal-aspect axes whose contents are all in data coordinates.
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    # Set FIG_PREVIEW_DIR to also drop PNGs somewhere scratch; handy when
    # iterating on layout, since SVG text overlap is easier to spot rasterized.
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# 1. Groupwise INT4 error against group size, clean weights vs outlier channels
# --------------------------------------------------------------------------


def quantize_groupwise_int4(w: np.ndarray, group: int) -> np.ndarray:
    """Symmetric absmax INT4 (codes -7..7) with one scale per contiguous group."""
    flat = w.reshape(-1, group)
    scale = np.abs(flat).max(axis=1, keepdims=True) / 7.0
    scale = np.where(scale == 0, 1.0, scale)
    codes = np.clip(np.rint(flat / scale), -7, 7)
    return (codes * scale).reshape(w.shape)


def fig_group_size_error() -> None:
    rng = np.random.default_rng(0)
    d_in, d_out = 4096, 4096
    groups = np.array([16, 32, 64, 128, 256, 512, 1024])

    clean = rng.standard_normal((d_out, d_in)).astype(np.float64)

    # 0.5% of input channels carry ~20x larger weights, the pattern PTQ methods
    # such as AWQ and SmoothQuant are built around.
    outlier = clean.copy()
    n_out = max(1, int(0.005 * d_in))
    cols = rng.choice(d_in, size=n_out, replace=False)
    outlier[:, cols] *= 20.0

    def sweep(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        denom = np.mean(w**2)
        mse = np.array([np.mean((w - quantize_groupwise_int4(w, g)) ** 2) for g in groups])
        bits = 4.0 + 16.0 / groups
        return mse / denom, bits

    clean_nmse, bits = sweep(clean)
    out_nmse, _ = sweep(outlier)

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    ax.plot(groups, clean_nmse, "o-", color=BLUE, lw=2.6, ms=7, label="Gaussian weights")
    ax.plot(groups, out_nmse, "o-", color=RED, lw=2.6, ms=7, label="0.5% outlier channels (20x)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(groups)
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlabel("group size G (weights per scale)")
    ax.set_ylabel("normalized MSE:  E[(w − ŵ)²] / E[w²]")
    ax.set_title("Quantization error grows with group size", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left")

    ratio = out_nmse[list(groups).index(128)] / clean_nmse[list(groups).index(128)]
    ax.annotate(
        f"at G = 128 the outlier tensor is\n{ratio:.0f}x worse than the clean one",
        xy=(128, out_nmse[list(groups).index(128)]),
        xytext=(150, out_nmse[0] * 0.55),
        fontsize=10,
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
    )

    ax2.plot(groups, bits, "o-", color=GREEN, lw=2.6, ms=7)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(groups)
    ax2.set_xticklabels([str(g) for g in groups])
    ax2.set_ylim(4.0, 5.1)
    ax2.set_xlabel("group size G")
    ax2.set_ylabel("effective bits per weight")
    ax2.set_title("...and so does the storage you save", fontsize=13, fontweight="bold", pad=12)
    for g, b in zip(groups, bits):
        if g in (32, 128, 1024):
            ax2.annotate(
                f"{b:.3f}",
                xy=(g, b),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=INK,
            )
    ax2.text(
        150,
        4.86,
        "4 + 16/G bits\n(one FP16 scale per group)",
        fontsize=10,
        color=MUTED,
        ha="center",
    )

    _finish(
        fig,
        "quant-group-size-error.svg",
        "Simulated on a 4096 x 4096 weight matrix, symmetric absmax INT4 with codes -7..7, seed 0.\n"
        "The clean curve is nearly flat: for well-behaved weights, group size buys almost nothing.\n"
        "The outlier curve is where the whole design question lives.",
    )


# --------------------------------------------------------------------------
# 2. KV cache versus weights as context and concurrency grow
# --------------------------------------------------------------------------


def fig_kv_vs_weights() -> None:
    # Llama-3-70B shape: 80 layers, 8 KV heads, head dim 128, GQA.
    layers, kv_heads, head_dim = 80, 8, 128
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 2  # K and V, BF16
    params = 70e9

    ctx = np.logspace(np.log2(512), np.log2(131072), 200, base=2)
    fig, ax = plt.subplots(figsize=(11.4, 5.6))

    for batch, color in [(1, BLUE), (8, GREEN), (32, AMBER), (128, RED)]:
        gb = batch * ctx * kv_bytes_per_token / 1e9
        ax.plot(ctx, gb, lw=2.8, color=color, label=f"KV cache, batch {batch}")

    ax.axhline(params * 2 / 1e9, color=INK, ls="--", lw=2)
    ax.axhline(params * 0.5 / 1e9, color=VIOLET, ls="--", lw=2)
    ax.axhspan(80, 640, color="#e0f2fe", zorder=0)

    # The batch-128 curve passes through the INT4 label near the left edge;
    # the same background wash the other annotations use keeps the text legible.
    label_box = dict(facecolor=BG, edgecolor="none", alpha=0.85, pad=2)
    ax.text(560, params * 2 / 1e9 * 1.14, "BF16 weights, 140 GB", fontsize=10, color=INK, bbox=label_box)
    ax.text(560, params * 0.5 / 1e9 * 1.14, "INT4 weights, 35 GB", fontsize=10, color=VIOLET, bbox=label_box)
    ax.text(
        120000,
        230,
        "one H100 (80 GB) up to an 8-GPU node (640 GB)",
        fontsize=10,
        color="#0369a1",
        ha="right",
        bbox=dict(facecolor=BG, edgecolor="none", alpha=0.85, pad=2),
    )

    # Crossover: batch 32 KV cache equals the INT4 weight footprint.
    t_cross = params * 0.5 / (32 * kv_bytes_per_token)
    ax.plot([t_cross], [params * 0.5 / 1e9], "o", color=AMBER, ms=10, zorder=5)
    ax.annotate(
        f"at batch 32 and {t_cross/1000:.1f}K tokens the KV cache\n"
        "already outweighs the INT4 model itself",
        xy=(t_cross, params * 0.5 / 1e9),
        xytext=(3000, 1.35),
        fontsize=10,
        color=AMBER,
        bbox=dict(facecolor=BG, edgecolor="none", alpha=0.9, pad=3),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
    )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(512, 131072)
    ax.set_ylim(0.2, 4000)
    ax.set_xticks([512, 2048, 8192, 32768, 131072])
    ax.set_xticklabels(["512", "2K", "8K", "32K", "128K"])
    ax.set_xlabel("context length per request (tokens)")
    ax.set_ylabel("GPU memory (GB)")
    ax.set_title(
        "For long context, the cache is the model", fontsize=14, fontweight="bold", pad=12
    )
    ax.legend(frameon=False, loc="upper left", ncols=2)

    _finish(
        fig,
        "kv-cache-vs-weights.svg",
        "Llama-3-70B shape: 80 layers, 8 KV heads (GQA), head dim 128, BF16 cache -> 320 KB per token per request.\n"
        "Weight memory is fixed; cache memory is the product of batch and context, which is why admission control,\n"
        "not weight quantization, is usually the binding constraint at long context.",
    )


# --------------------------------------------------------------------------
# 3. Speculative decoding: expected speedup has an interior optimum in k
# --------------------------------------------------------------------------


def fig_specdec_optimal_k() -> None:
    k = np.arange(1, 21)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    def speedup(k, a, cd):
        committed = (1 - a ** (k + 1)) / (1 - a)
        return committed / (1 + k * cd)

    cd = 0.08
    # Labelled at the right end of each curve rather than in a legend box, which
    # would sit on top of the low-acceptance curves.
    for a, color in [(0.5, BLUE), (0.6, GREEN), (0.7, AMBER), (0.8, ORANGE), (0.9, RED)]:
        s = speedup(k, a, cd)
        ax.plot(k, s, lw=2.6, color=color)
        best = int(k[np.argmax(s)])
        ax.plot([best], [s.max()], "o", color=color, ms=9, zorder=5)
        ax.annotate(
            f"a = {a}",
            xy=(k[-1], s[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=color,
        )

    ax.axhline(1.0, color=MUTED, ls=":", lw=1.6)
    ax.text(1.2, 1.04, "break-even", fontsize=10, color=MUTED, va="bottom")
    ax.set_xticks([1, 4, 8, 12, 16, 20])
    ax.set_xlim(0.5, 23.5)
    ax.set_ylim(0.6, None)
    ax.set_xlabel("draft length k")
    ax.set_ylabel("expected speedup over plain decode")
    ax.set_title(
        f"Optimal draft length, draft cost {cd} target-steps per token",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    # How the optimum moves with draft cost.
    alphas = np.linspace(0.30, 0.95, 140)
    for cd2, color in [(0.02, GREEN), (0.08, AMBER), (0.20, RED)]:
        best_k = [int(np.argmax([speedup(kk, a, cd2) for kk in k]) + 1) for a in alphas]
        ax2.plot(alphas, best_k, lw=2.8, color=color, label=f"draft cost {cd2}")
    ax2.set_xlabel("acceptance rate a")
    ax2.set_ylabel("k that maximizes speedup")
    ax2.set_ylim(0, 21)
    ax2.set_title("A cheaper draft earns a longer draft", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=10)

    _finish(
        fig,
        "specdec-optimal-k.svg",
        "Speedup = [(1 - a^(k+1)) / (1 - a)] / (1 + k*c_d), the closed form derived in module 13.\n"
        "Dots mark the maximizing k. The curve is flat near its peak, which is why serving stacks tune k\n"
        "adaptively from the recent acceptance rate rather than searching for an exact optimum.",
    )


# --------------------------------------------------------------------------
# 4. Tensor-parallel decode scaling: the collective term flattens the curve
# --------------------------------------------------------------------------


def fig_tp_decode_scaling() -> None:
    # 70B BF16 on H100 SXM: 140 GB over 3.35 TB/s per GPU; 80 layers,
    # 2 all-reduces per layer at a fixed 10 us effective latency (batch-1
    # payloads are ~16 KB, so the bandwidth term is nanoseconds).
    mem_ms_tp1 = 140e9 / 3.35e12 * 1e3
    comm_ms = 80 * 2 * 10e-6 * 1e3

    p = np.array([1, 2, 4, 8])
    ideal = mem_ms_tp1 / p
    real = ideal + np.where(p > 1, comm_ms, 0.0)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    ax.plot(p, ideal, "o--", color=MUTED, lw=2.2, ms=7, label="memory floor alone (41.79/p)")
    ax.plot(p, real, "o-", color=BLUE, lw=2.8, ms=8, label="with 160 all-reduces @ 10 us")
    ax.axhline(comm_ms, color=RED, ls=":", lw=1.8)
    ax.text(1.05, comm_ms * 1.12, "collective term: 1.6 ms, independent of p", fontsize=10, color=RED)
    ax.set_xscale("log", base=2)
    ax.set_xticks(p)
    ax.set_xticklabels([str(v) for v in p])
    ax.set_xlabel("tensor-parallel degree p")
    ax.set_ylabel("decode step floor (ms)")
    ax.set_title("The term parallelism cannot shrink", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper right", fontsize=10)

    speedup = real[0] / real
    ax2.plot(p, p, "--", color=MUTED, lw=2.0, label="ideal (p)")
    ax2.plot(p, speedup, "o-", color=GREEN, lw=2.8, ms=8, label="achieved")
    for pv, sv in zip(p[1:], speedup[1:]):
        ax2.annotate(
            f"{sv:.2f}x",
            xy=(pv, sv),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color=GREEN,
        )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(p)
    ax2.set_xticklabels([str(v) for v in p])
    ax2.set_xlabel("tensor-parallel degree p")
    ax2.set_ylabel("effective speedup over TP 1")
    ax2.set_title("Efficiency falls as p rises: 93%, 87%, 77%", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=10)

    _finish(
        fig,
        "dist-tp-decode-scaling.svg",
        "Step floor = 140 GB / (p x 3.35 TB/s) + 160 x 10 us for p > 1; batch-1 decode of a 70B BF16 model.\n"
        "The 10 us is a representative small-message NVLink all-reduce latency; the 16 KB payload's wire time\n"
        "is nanoseconds. TP 1 is a bookkeeping baseline - 140 GB does not fit on one 80 GB GPU.",
    )


# --------------------------------------------------------------------------
# 5. MoE decode intensity: batching buys E/k times less reuse
# --------------------------------------------------------------------------


def fig_moe_decode_intensity() -> None:
    B = np.unique(np.round(np.logspace(0, 4.3, 220)).astype(int)).astype(float)
    ridge = 295.0
    b_bytes = 2.0  # BF16

    def m_touched(batch, experts, k):
        return experts * (1.0 - (1.0 - k / experts) ** batch)

    configs = [
        ("Mixtral-shaped: E=8, k=2", 8, 2, ORANGE),
        ("DeepSeek-shaped: E=256, k=8", 256, 8, VIOLET),
    ]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))

    for label, E, k, color in configs:
        ax.plot(B, m_touched(B, E, k), lw=2.8, color=color, label=label)
        ax.axhline(E, color=color, ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("decode batch size B (tokens this step)")
    ax.set_ylabel("expected distinct experts touched, m(B)")
    ax.set_title("The union of routed experts saturates fast", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="lower right", fontsize=10)

    ax2.plot(B, 2 * B / b_bytes, lw=2.4, color=BLUE, label="dense: I = B")
    crossings = []
    for label, E, k, color in configs:
        intensity = 2 * B * k / (m_touched(B, E, k) * b_bytes)
        ax2.plot(B, intensity, lw=2.8, color=color, label=label)
        # Interpolate the ridge crossing in log-log space (the grid is coarse).
        cross = float(np.exp(np.interp(np.log(ridge), np.log(intensity), np.log(B))))
        crossings.append((label, cross, color))
    ax2.axhline(ridge, color=INK, ls="--", lw=1.8)
    ax2.text(1.3, ridge * 1.25, "H100 ridge point, 295 FLOP/byte", fontsize=10, color=INK)
    for label, cross, color in crossings:
        ax2.plot([cross], [ridge], "o", color=color, ms=9, zorder=5)
        ax2.annotate(
            f"B = {cross:,.0f}",
            xy=(cross, ridge),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color=color,
        )
    ax2.plot([ridge], [ridge], "o", color=BLUE, ms=9, zorder=5)
    ax2.annotate("B = 295", xy=(ridge, ridge), xytext=(0, 10), textcoords="offset points",
                 ha="center", fontsize=10, color=BLUE)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("decode batch size B")
    ax2.set_ylabel("expert-weight arithmetic intensity (FLOP/byte)")
    ax2.set_title("Each unit of batch buys E/k times less reuse", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=10)

    _finish(
        fig,
        "moe-decode-intensity.svg",
        "m(B) = E(1 - (1 - k/E)^B) under uniform independent routing; I = 2Bk / (m(B) b) for BF16 expert weights,\n"
        "counting expert FLOPs and expert bytes only (attention and shared weights stay dense). Ridge crossings:\n"
        "dense at B = 295, Mixtral-shaped at B = 1,180, DeepSeek-shaped at B = 9,440 - the E/k dilution.",
    )


# --------------------------------------------------------------------------
# 6. Serving latency vs load, and coordinated omission (module 17's queue)
# --------------------------------------------------------------------------


def _fcfs_waits(gaps: np.ndarray, services: np.ndarray) -> np.ndarray:
    waits = np.empty_like(gaps)
    now = 0.0
    free = 0.0
    for i in range(len(gaps)):
        now += gaps[i]
        start = now if now > free else free
        waits[i] = start - now
        free = start + services[i]
    return waits


def fig_latency_vs_load() -> None:
    rng = np.random.default_rng(17)
    prefill, itl = 40.0, 5.0
    n_req, warm = 100_000, 10_000
    mean_service = prefill + itl * (16 + 256) / 2.0

    rhos = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95])
    p50s, p99s, means, pk = [], [], [], []
    for rho in rhos:
        lam = rho / mean_service
        gaps = rng.exponential(1.0 / lam, n_req)
        services = prefill + itl * rng.integers(16, 257, n_req)
        waits = _fcfs_waits(gaps, services)[warm:]
        ttft = waits + prefill
        p50s.append(np.percentile(ttft, 50))
        p99s.append(np.percentile(ttft, 99))
        means.append(ttft.mean())
        es2 = (services**2).mean()
        pk.append(lam * es2 / (2 * (1 - rho)) + prefill)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax.plot(rhos, np.array(p99s) / 1e3, "o-", color=RED, lw=2.8, ms=7, label="TTFT p99")
    ax.plot(rhos, np.array(p50s) / 1e3, "o-", color=BLUE, lw=2.8, ms=7, label="TTFT p50")
    ax.plot(rhos, np.array(means) / 1e3, "o-", color=GREEN, lw=2.0, ms=5, label="TTFT mean (measured)")
    ax.plot(rhos, np.array(pk) / 1e3, "--", color=INK, lw=1.8, label="mean (Pollaczek-Khinchine)")
    ax.set_yscale("log")
    ax.set_xlabel("utilization rho")
    ax.set_ylabel("TTFT (seconds)")
    ax.set_title("The hockey stick: capacity is a cliff, not a point", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", fontsize=10)

    # Coordinated omission at rho = 0.98: open loop vs 16 closed-loop clients.
    rho = 0.98
    lam = rho / mean_service
    n_co = 20_000
    gaps = rng.exponential(1.0 / lam, n_co)
    services = prefill + itl * rng.integers(16, 257, n_co)
    open_ttft = _fcfs_waits(gaps, services)[2000:] + prefill

    n_clients = 16
    think = n_clients / lam - mean_service
    import heapq

    pend = [(rng.exponential(think), c) for c in range(n_clients)]
    heapq.heapify(pend)
    free = 0.0
    closed = []
    for _ in range(n_co):
        arr, c = heapq.heappop(pend)
        start = arr if arr > free else free
        svc = prefill + itl * float(rng.integers(16, 257))
        free = start + svc
        closed.append(start - arr)
        heapq.heappush(pend, (free + rng.exponential(think), c))
    closed_ttft = np.array(closed[2000:]) + prefill

    labels = ["p50", "p90", "p99"]
    qs = [50, 90, 99]
    xpos = np.arange(len(qs))
    open_vals = [np.percentile(open_ttft, q) / 1e3 for q in qs]
    closed_vals = [np.percentile(closed_ttft, q) / 1e3 for q in qs]
    width = 0.36
    ax2.bar(xpos - width / 2, open_vals, width, color=RED, label="open loop (honest)")
    ax2.bar(xpos + width / 2, closed_vals, width, color=BLUE, label="closed loop, 16 clients")
    for x, ov, cv in zip(xpos, open_vals, closed_vals):
        ax2.text(x - width / 2, ov * 1.04, f"{ov:.0f}s", ha="center", fontsize=10, color=RED)
        ax2.text(x + width / 2, cv * 1.04, f"{cv:.1f}s", ha="center", fontsize=10, color=BLUE)
    ax2.set_yscale("log")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("TTFT (seconds)")
    ax2.set_title("Coordinated omission at rho = 0.98", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=10)

    _finish(
        fig,
        "bench-latency-vs-load.svg",
        "Single-server FCFS queue, service = 40 ms prefill + 5 ms x Uniform{16..256} tokens, Poisson arrivals,\n"
        "100k requests per load with 10k warmup dropped, seed 17. The measured mean tracks Pollaczek-Khinchine\n"
        "at every load; the p99 must be measured. Right: the same server probed two ways - the closed-loop\n"
        "generator backs off exactly when the server congests, and its p99 is a small multiple of p50.",
    )


# --------------------------------------------------------------------------
# Block diagrams
#
# The plots above answer "how does this quantity behave?". Most of this course
# is instead about *what flows where* — a tile through a kernel, a block
# through a cache, a draft token through a verifier — and a curve cannot
# answer that. The toolkit lives in diagramkit.py, shared with the other
# course figure scripts so every course in the repo draws in the same ink.
#
# Two mechanical checks run on every diagram at write time and print to
# stdout: a label wider than its own box, and a label sitting on top of
# something else. Both are defects a reader sees at a glance and an author,
# having placed each piece deliberately, tends not to.
# --------------------------------------------------------------------------

import diagramkit
from diagramkit import Diagram, SOFT

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


# --------------------------------------------------------------------------
# 7. Where a decode step's time actually goes
# --------------------------------------------------------------------------


def fig_decode_journey() -> None:
    """One generated token's path through the machine, budget by budget."""
    d = Diagram(124, caption_lines=4)

    req = d.box(30, 118, "one request wants a token", w=48, h=13, kind="key")
    sched = d.box(30, 100, "scheduler", sub="picks this step's batch", w=48, h=13)
    d.arrow(req, sched)
    d.note(60, 116, "queueing delay lives here", ha="left", scale=0.80, color=SOFT)

    stack = d.column(
        30, 82,
        [
            ("read the layer's weights", "HBM -> on-chip", "warn"),
            ("read this request's KV", "HBM -> on-chip", "warn"),
            ("the matmuls themselves", "tensor cores", "alt"),
            ("write the new K, V back", "on-chip -> HBM", "warn"),
        ],
        gap=5.0, w=48, h=12,
    )
    d.arrow(sched, stack[0])
    d.group(stack, "repeated once per layer", above=True)

    sample = d.box(30, 5, "sample one token", w=48, h=13, kind="key")
    d.arrow(stack[-1], sample)

    # The right-hand column names the budget each stage spends.
    for node, budget in zip(stack, ["weight bandwidth", "KV capacity\nand bandwidth",
                                    "FLOPs", "KV capacity"]):
        d.note(60, node.y, budget, ha="left", scale=0.80, color=SOFT)

    d.note(60, 5, "Three of the four stages are\nmemory traffic. Only one is\n"
                  "arithmetic, and at batch 1 it\nfinishes first and waits.",
           ha="left", scale=0.80, italic=True)

    d.finish(
        "stack-decode-journey.svg",
        "One decode step, stage by stage, with the budget each stage spends. Three of the four\n"
        "stages are pure memory traffic and only one is arithmetic, which is why at small batch\n"
        "the tensor cores finish early and wait. Almost every optimization in this course is a\n"
        "way of moving fewer bytes, not a way of doing less arithmetic.",
    )


# --------------------------------------------------------------------------
# 8. Prefill and decode are the same weights at two arithmetic intensities
# --------------------------------------------------------------------------


def fig_prefill_vs_decode() -> None:
    """The same layer, two request shapes, two different bottlenecks."""
    d = Diagram(92, caption_lines=5)

    d.note(50, 90, "the same weight matrix, read once either way",
           ha="center", va="top", scale=0.84, italic=True)

    d.note(3, 74, "PREFILL", ha="left", scale=0.84)
    pf_in = d.box(20, 66, "2,048 prompt tokens", sub="one big activation", w=32, h=13, kind="key")
    pf_w = d.box(53, 66, "W", sub="d x d weights", w=18, h=13, kind="inert")
    pf_out = d.box(84, 66, "2,048 outputs", w=26, h=13, kind="key")
    d.arrow(pf_in, pf_w)
    d.arrow(pf_w, pf_out)
    d.note(50, 55, "2,048 rows share one read of W  ->  intensity ~ 2,048 FLOP/byte  ->  compute-bound",
           ha="center", scale=0.80)

    d.note(3, 40, "DECODE", ha="left", scale=0.84)
    dc_in = d.box(20, 32, "1 token", sub="one row", w=32, h=13, kind="key")
    dc_w = d.box(53, 32, "W", sub="the same d x d", w=18, h=13, kind="inert")
    dc_out = d.box(84, 32, "1 output", w=26, h=13, kind="key")
    d.arrow(dc_in, dc_w)
    d.arrow(dc_w, dc_out)
    d.note(50, 21, "1 row shares one read of W  ->  intensity ~ 1 FLOP/byte  ->  memory-bound",
           ha="center", scale=0.80)

    d.note(50, 9, "Batching decode is the fix, and the only one that does not touch the model:\n"
                  "32 requests share one read of W, and the intensity goes up by 32.",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "stack-prefill-vs-decode.svg",
        "Prefill and decode run identical arithmetic on identical weights and land on opposite\n"
        "sides of the roofline. The difference is not the math but how many rows of work share one\n"
        "trip to memory: 2,048 in prefill, 1 in single-request decode. With BF16 weights the\n"
        "arithmetic intensity is exactly that row count, which is why most of the serving machinery\n"
        "in this course exists to raise it.",
    )


# --------------------------------------------------------------------------
# 9. Groupwise INT4: what is stored, and how the bytes are recovered
# --------------------------------------------------------------------------


def fig_int4_pipeline() -> None:
    """One group of eight weights, all the way down to packed nibbles."""
    d = Diagram(118, caption_lines=4)

    d.note(50, 117, "one group of 8 weights, taken along the input dimension",
           ha="center", va="top", scale=0.84, italic=True)

    src = d.box(50, 106, "-0.42   0.11   0.87   -0.05   0.33   -0.61   0.02   0.19",
                sub="fp32: 8 values, 32 bytes", w=88, h=13, kind="key")

    fwd = d.column(
        28, 96,
        [
            ("s = max |x| / 7", "0.87 / 7 = 0.1243", "op"),
            ("q = round(x / s)", "-3   1   7   0   3   -5   0   2", "op"),
            ("clip to [-7, 7]", "now fits in 4 signed bits", "op"),
            ("+8, into [1, 15]", "5   9   15   8   11   3   8   10", "op"),
            ("two codes per byte", "even index low, odd index high", "alt"),
        ],
        gap=4.0, w=44, h=12,
    )
    # The source box is wider than the column under it; leaving from its
    # bottom edge directly above the column keeps this arrow vertical like
    # every other one in the chain.
    d.arrow((fwd[0].x, src.bottom[1]), fwd[0])

    stored = d.box(78, 26, "4 payload bytes\n+ 2 bytes of scale", sub="one fp16 scale per group",
                   w=38, h=17, kind="key")
    d.arrow(fwd[-1], stored)
    d.note(78, 8, "6 bytes for 8 weights is\n6.0 bits/weight at group 8.\nAt group 64 the scale\n"
                  "amortizes away: 4 + 16/64\n= 4.25 bits/weight.",
           ha="center", scale=0.80)

    back = d.box(28, 8, "x_hat = q * s", sub="all the kernel ever needs", w=44, h=12, kind="alt")
    d.arrow(fwd[-1], back)
    d.note(52, 8, "dequantize", ha="left", scale=0.80, color=SOFT)

    d.note(78, 66, "The scale is what gives\nthe integers units. A 7\nalone does not say\n"
                   "whether it means 0.87\nor 87.",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "quant-int4-pipeline.svg",
        "Groupwise symmetric INT4 applied to one group of eight weights. The integer codes are\n"
        "only half the format: without the per-group scale they carry no units at all. Packing\n"
        "two codes per byte is what turns \"an int8 tensor holding small numbers\" into an actual\n"
        "four-bit format, and the scale is metadata the bits-per-weight count has to include.",
    )


# --------------------------------------------------------------------------
# 10. LoRA: the two forward paths, and what each costs
# --------------------------------------------------------------------------


def fig_lora_paths() -> None:
    """The adapter branch at train time, and the folded weight at serve time."""
    d = Diagram(100, caption_lines=4)

    d.note(3, 98, "TRAINING, AND SERVING MANY ADAPTERS AT ONCE", ha="left", va="top", scale=0.80)

    x1 = d.box(13, 78, "x", sub="(batch, d_in)", w=18, h=13, kind="key")
    base = d.box(46, 88, "W  (frozen)", sub="d_out x d_in", w=34, h=13, kind="inert")
    a = d.box(38, 66, "A", sub="r x d_in", w=18, h=13, kind="alt")
    b = d.box(62, 66, "B", sub="d_out x r", w=18, h=13, kind="alt")
    add = d.box(80, 78, "+", w=12, h=13)
    y1 = d.box(95, 78, "y", w=13, h=13)

    d.arrow(x1, base)
    d.arrow(x1, a)
    d.arrow(a, b, label="rank r")
    d.arrow(base, add)
    d.arrow(b, add)
    d.arrow(add, y1)
    d.group([a, b], "trainable: r(d_in + d_out) parameters, and the only optimizer state",
            above=False)
    d.note(46, 46, "two extra matmuls on every call, one extra activation to keep",
           ha="center", scale=0.80, italic=True)

    d.note(3, 38, "SERVING ONE ADAPTER", ha="left", va="top", scale=0.80)

    x2 = d.box(13, 24, "x", sub="(batch, d_in)", w=18, h=13, kind="key")
    merged = d.box(50, 24, "W + (alpha / r) B A", sub="one d_out x d_in matrix", w=46, h=13, kind="key")
    y2 = d.box(88, 24, "y", w=14, h=13)
    d.arrow(x2, merged)
    d.arrow(merged, y2)
    d.note(50, 9, "identical arithmetic, one matmul, zero added latency — but the base weight\n"
                  "now belongs to this adapter, so a second adapter needs a second copy of it",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "lora-two-paths.svg",
        "One function, computed two ways. Keeping A and B separate costs two small matmuls on\n"
        "every call but lets a single base model serve many adapters at once; folding them into\n"
        "W costs nothing at run time and dedicates the weights to one adapter. Which is right is\n"
        "a serving question rather than a modelling one — the merge is exact either way.",
    )


# --------------------------------------------------------------------------
# 11. The online-softmax recurrence, as the kernel actually runs it
# --------------------------------------------------------------------------


def fig_flash_dataflow() -> None:
    """Naive attention against the tiled loop, with the running statistics."""
    d = Diagram(150, caption_lines=5)

    d.note(3, 149, "NAIVE  —  every intermediate is a real tensor in HBM",
           ha="left", va="top", scale=0.80)
    d.row(
        137, 0,
        [
            ("Q K^T / sqrt(d)", None, "op"),
            ("scores (L, L)", "written to HBM", "warn"),
            ("softmax", "read, then written", "warn"),
            ("probs x V", None, "op"),
        ],
        gap=2.5, w=23, h=14,
    )
    d.brace(0, 99.5, 126, "two L x L tensors written and read back, per head, per layer")

    d.note(3, 119, "TILED  —  the same numbers, one (64, 64) block at a time",
           ha="left", va="top", scale=0.80)

    stats = d.box(42, 106, "three running statistics, per query row",
                  sub="m = -inf          l = 0          O = 0", w=62, h=13, kind="alt")
    d.note(78, 106, "one Q tile of 64 rows\nstays on chip for the\nwhole loop",
           ha="left", scale=0.80, color=SOFT)

    body = d.column(
        42, 88,
        [
            ("s = q K_j^T / sqrt(d)", "(64, 64) — the only score block that ever exists", "key"),
            ("m' = max(m, max s)        alpha = e^(m - m')",
             "the new running max, and how stale m left O and l", "op"),
            ("p = e^(s - m')", "this tile's unnormalized weights", "op"),
            ("l <- alpha l + sum p        O <- alpha O + p V_j",
             "one alpha, both lines", "alt"),
        ],
        gap=4.0, w=62, h=13,
    )
    d.arrow(stats, body[0])
    d.group(body, "for each KV tile j", above=True)
    d.elbow(body[-1], body[0], x=4, label="next tile")

    out = d.box(42, 12, "O / l", sub="divide once, after the loop", w=44, h=13, kind="key")
    d.arrow(body[-1], out)

    d.note(79, 30, "Rescale l and not O,\nor O and not l, and\nthe output is quietly\nwrong — this is the\n"
                   "line people get wrong.",
           ha="left", scale=0.80, italic=True)

    d.finish(
        "attn-online-softmax-dataflow.svg",
        "The online-softmax recurrence, drawn the way the kernel runs it. Naive attention builds the\n"
        "whole L x L score matrix in memory and reads it back twice; the tiled loop never holds more\n"
        "than one (64, 64) block, carrying three small running statistics from tile to tile instead.\n"
        "The arithmetic is identical. What changes is how many bytes cross the memory bus, and at\n"
        "long context that is essentially the whole cost.",
    )


# --------------------------------------------------------------------------
# 12. Paged KV: logical positions, a block table, and a recycled block
# --------------------------------------------------------------------------


def fig_paged_kv() -> None:
    """Why a block table exists, and what a freed block looks like afterwards."""
    d = Diagram(102, caption_lines=4)

    d.note(50, 101, "block size B = 16 tokens;   block = table[pos // B],   slot = pos % B",
           ha="center", va="top", scale=0.84, italic=True)

    d.note(3, 94, "WHAT EACH REQUEST THINKS IT HAS", ha="left", va="top", scale=0.80)
    # Both requests on one row: each logical block then gets its own arrow
    # into the table with nothing in the way.
    d.lane(80, "request A", x=12)
    a0 = d.span(13, 33, 80, h=8, kind="key", label="tokens 0-15")
    a1 = d.span(33, 53, 80, h=8, kind="key", label="tokens 16-31")
    d.lane(80, "request B", x=68)
    b0 = d.span(69, 89, 80, h=8, kind="alt", label="tokens 0-15")

    table = d.box(50, 60, "block table", sub="A -> [4, 1]          B -> [0]", w=58, h=15)
    for logical in (a0, a1, b0):
        d.arrow(logical, table)

    d.note(3, 46, "WHAT THE POOL HOLDS", ha="left", va="top", scale=0.80)
    pool = []
    for i in range(6):
        kind = {0: "alt", 1: "key", 4: "key"}.get(i, "inert")
        x0 = 4 + i * 15.8
        pool.append(d.span(x0, x0 + 14.2, 24, h=9, kind=kind, label=f"block {i}"))
        owner = {0: "B, 0-15", 1: "A, 16-31", 4: "A, 0-15"}.get(i, "free")
        d.note(x0 + 7.1, 17, owner, ha="center", scale=0.80,
               color=SOFT if owner == "free" else MUTED)
    for i in (0, 1, 4):
        d.arrow(table, pool[i])

    d.note(50, 6, "Block 4 holds A's first tokens and block 1 its last. A request's blocks need not be\n"
                  "adjacent, and that is the whole point: blocks 2, 3 and 5 are available to anyone right\n"
                  "now, rather than to whoever happens to own the memory next to them.",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "kv-paged-block-table.svg",
        "A paged KV cache. The request addresses a contiguous run of token positions; the pool\n"
        "hands out fixed-size blocks wherever they happen to be free, and one small table per\n"
        "request translates between the two. That indirection is what lets a finished request's\n"
        "memory be reused immediately instead of waiting for a whole batch to drain.",
    )


# --------------------------------------------------------------------------
# 13. The continuous-batching scheduler loop
# --------------------------------------------------------------------------


def fig_scheduler_loop() -> None:
    """What one iteration of a continuous-batching server does, in order."""
    d = Diagram(108, caption_lines=4)

    waiting = d.box(50, 98, "waiting queue", sub="arrived, not yet admitted", w=44, h=14, kind="inert")
    d.note(76, 98, "Admission is gated\nby free blocks, not\nby a slot count: a\nrequest admitted\n"
                   "must be able to grow.",
           ha="left", scale=0.80, italic=True)

    loop = d.column(
        50, 80,
        [
            ("1. admit what fits", "enough blocks for growth, not just for now", "key"),
            ("2. write each active request's new K, V", "into its own block, at pos % B", "op"),
            ("3. one batched decode step", "every active request contributes one query", "alt"),
            ("4. retire finished, free their blocks", "returned to the pool, not zeroed", "key"),
        ],
        gap=4.0, w=64, h=12,
    )
    d.arrow(waiting, loop[0])
    d.group(loop, "one iteration", above=True)
    d.elbow(loop[3], loop[0], x=12, label="next iteration")

    free = d.box(50, 6, "free block list", sub="the real admission limit", w=52, h=13, kind="inert")
    d.arrow(loop[3], free)
    d.elbow(free, loop[0], x=88, dashed=True)

    d.finish(
        "serve-scheduler-loop.svg",
        "One iteration of a continuous-batching scheduler: every active request advances exactly one\n"
        "token. The batch is rebuilt every step rather than once per request, so a sequence that\n"
        "finishes early gives back its slot and its KV blocks immediately. A static batch runs only\n"
        "step 3, and the short request's slot then sits idle for the long request's remaining tokens.",
    )


# --------------------------------------------------------------------------
# 14. Speculative decoding: draft, verify in one pass, accept a prefix
# --------------------------------------------------------------------------


def fig_specdec_dataflow() -> None:
    """Why k draft tokens cost one target pass rather than k of them."""
    d = Diagram(116, caption_lines=6)

    # Four columns, one per drafted position, kept aligned from the draft row
    # through the verifier down to the outcome row: the picture's point is
    # that k sequential draft steps become k parallel positions in one pass.
    d.note(3, 114, "DRAFT  —  k = 4 sequential steps of a small model, each nearly free",
           ha="left", va="top", scale=0.80)
    draft = d.row(
        102, 4,
        [("draft step 1", "q(x_1)", "alt"), ("draft step 2", "q(x_2)", "alt"),
         ("draft step 3", "q(x_3)", "alt"), ("draft step 4", "q(x_4)", "alt")],
        gap=4.0, w=20, h=15,
    )

    target = d.box(50, 72, "VERIFY  —  one forward pass of the target model",
                   sub="the k drafted tokens are already known, so every position is\n"
                       "scored at once: prefill's shape, k + 1 wide, one weight read",
                   w=92, h=20, kind="key")
    for step in draft:
        d.arrow(step, (step.x, target.top[1]))

    rule = d.box(50, 46, "accept x_i with probability min(1, p(x_i) / q(x_i))",
                 sub="on the first rejection, resample from the normalized residual",
                 w=84, h=17)
    d.arrow(target, rule)

    out = d.row(
        22, 4,
        [("accept x_1", "commit", "alt"), ("accept x_2", "commit", "alt"),
         ("reject x_3", "resample here", "warn"), ("discard x_4", "never examined", "inert")],
        gap=4.0, w=20, h=14, arrows=False,
    )
    for o in out:
        d.arrow((o.x, rule.bottom[1]), o)
    d.brace(4, 72, 8, "3 tokens committed for one target pass")

    d.finish(
        "specdec-draft-verify.svg",
        "Speculative decoding in one picture. Drafting is still sequential, but it runs on a model\n"
        "small enough that its steps are nearly free. Verification is where the win is: because the\n"
        "k drafted tokens are already known, the target can score all k + 1 positions in a single\n"
        "forward pass with prefill's shape rather than decode's. The accept/reject rule then makes\n"
        "the committed prefix distributed exactly as if the target had sampled it alone — for any\n"
        "draft model at all, so a bad draft costs speed and never correctness.",
    )


# --------------------------------------------------------------------------
# 15. A tensor-parallel transformer block, and its two collectives
# --------------------------------------------------------------------------


def fig_tp_block() -> None:
    """Column-parallel then row-parallel, and why that ordering needs one all-reduce."""
    d = Diagram(118, caption_lines=4)

    x = d.box(37, 110, "x", sub="the full activation, replicated on every rank",
              w=72, h=12, kind="key")

    downs = []
    for i, cx in enumerate((11, 37, 63)):
        up = d.box(cx, 86, f"W1 cols {i}", sub="d x (4d / p)", w=18, h=14, kind="inert")
        act = d.box(cx, 66, "GELU", sub="local", w=18, h=14, kind="alt")
        down = d.box(cx, 46, f"W2 rows {i}", sub="(4d / p) x d", w=18, h=14, kind="inert")
        # Straight down from x's bottom edge into each rank's column: a
        # diagonal fan-out from x's centre runs through the group labels.
        d.arrow((cx, x.bottom[1]), up)
        d.arrow(up, act)
        d.arrow(act, down)
        d.group([up, act, down], f"rank {i}", above=True, pad=2.5)
        downs.append(down)

    ar = d.box(37, 22, "all-reduce", sub="the only communication in the MLP", w=72, h=13, kind="key")
    for down in downs:
        d.arrow(down, (down.x, ar.top[1]))

    y = d.box(37, 4, "y", sub="replicated again, ready for the next block", w=72, h=12, kind="key")
    d.arrow(ar, y)

    d.note(78, 86, "split by output:\neach rank owns\nwhole columns, so\nits slice of the\n"
                   "hidden layer is\ncomplete", ha="left", scale=0.80)
    d.note(78, 46, "split by input:\neach rank sees only\npart of the hidden\nlayer, so its output\n"
                   "is a partial sum,\nnot an answer", ha="left", scale=0.80)

    d.finish(
        "dist-tp-block-collectives.svg",
        "Tensor parallelism across three ranks. Splitting the first matrix by columns and the second\n"
        "by rows is not a convention — it is the ordering that keeps the nonlinearity local. Each\n"
        "rank holds complete hidden units, applies GELU to them alone, and only then produces a\n"
        "partial sum that a single all-reduce turns back into the answer.",
    )


# --------------------------------------------------------------------------
# 16. Sequence packing, and the mask that makes it legitimate
# --------------------------------------------------------------------------


def fig_sequence_packing() -> None:
    """Padded batching against packing, and the block-diagonal mask it requires."""
    d = Diagram(114, caption_lines=5)

    d.note(3, 112, "PADDED BATCHING  —  every row as long as the longest",
           ha="left", va="top", scale=0.80)
    y = 100
    for length, name in [(38, "seq A"), (14, "seq B"), (60, "seq C"), (22, "seq D")]:
        d.lane(y, name, x=17)
        d.span(20, 20 + length, y, h=7, kind="key", label=name[-1])
        if length < 60:
            d.span(20 + length, 80, y, h=7, kind="inert")
        y -= 9
    d.brace(20, 80, 65, "4 rows x 60 slots = 240 slots for 134 real tokens: 56% useful")

    d.note(3, 54, "PACKED  —  first-fit decreasing, same capacity per row",
           ha="left", va="top", scale=0.80)
    for y, name, items in [(44, "pack 0", [(60, "C")]),
                           (35, "pack 1", [(38, "A"), (22, "D")]),
                           (26, "pack 2", [(14, "B")])]:
        d.lane(y, name, x=17)
        x0 = 20.0
        for length, label in items:
            d.span(x0, x0 + length, y, h=7, kind="key", label=label)
            x0 += length
        if x0 < 80:
            d.span(x0, 80, y, h=7, kind="inert")
    d.brace(20, 80, 20, "3 rows x 60 slots = 180 slots for the same 134 tokens: 74% useful")

    d.box(50, 6, "and a block-diagonal attention mask",
          sub="allowed only where both tokens belong to the same sequence",
          w=76, h=14, kind="warn")
    d.finish(
        "protein-sequence-packing.svg",
        "Packing removes padding by putting several sequences in one row, which immediately creates\n"
        "the problem padding never had: the sequences are now neighbours. What keeps packed inference\n"
        "identical to independent inference is not the packing but the block-diagonal mask. A 2D\n"
        "padding mask cannot express it: that mask says which slots hold a real token, not which\n"
        "sequence each real token belongs to — so without a per-pair mask, A attends to D.",
    )


# --------------------------------------------------------------------------
# 17. The online-softmax merge, on real numbers
# --------------------------------------------------------------------------


def fig_online_softmax_worked() -> None:
    d = Diagram(118, caption_lines=5)

    d.note(50, 116, "one row of 8 attention scores, arriving as two blocks of 4",
           ha="center", va="top", scale=0.84, italic=True)

    for i, s in enumerate([1, 3, 2, 0, 4, 2, 5, 1]):
        x0 = 10 + i * 10
        d.span(x0, x0 + 10, 104, h=8, kind="key" if i < 4 else "alt", label=str(s))
    d.brace(10, 50, 97, "block A")
    d.brace(50, 90, 97, "block B")

    a = d.box(27, 80, "m_A = 3", sub="l_A = e^-2 + e^0 + e^-1 + e^-3\n= 1.5530",
              w=42, h=17, kind="key")
    b = d.box(73, 80, "m_B = 5", sub="l_B = e^-1 + e^-3 + e^0 + e^-4\n= 1.4360",
              w=42, h=17, kind="alt")

    merge = d.box(50, 56, "m_new = max(3, 5) = 5",
                  sub="alpha_A = e^(3 - 5) = 0.1353          alpha_B = e^(5 - 5) = 1",
                  w=88, h=16)
    d.arrow(a, merge)
    d.arrow(b, merge)

    got = d.box(50, 36, "l_new = 0.1353 x 1.5530  +  1 x 1.4360  =  1.6462",
                w=88, h=13, kind="key")
    d.arrow(merge, got)

    d.note(50, 25, "the same row, computed in one shot", ha="center", scale=0.80, italic=True)

    d.box(50, 13, "m = 5,     l = 1.6462", w=88, h=17, kind="alt",
          sub="0.0183 + 0.1353 + 0.0498 + 0.0067 + 0.3679 + 0.0498 + 1.0000 + 0.0183")

    d.finish(
        "attn-online-softmax-worked.svg",
        "The merge rule on real numbers. Block A was summed against its own maximum of 3 and block B\n"
        "against 5; the correction factor rescales A's partial sum into B's reference frame before\n"
        "the two are added. The result agrees with summing all eight terms against the final maximum\n"
        "to every digit, and it has to: the two expressions are the same sum, regrouped. Nothing here\n"
        "is an approximation, which is why a tiled kernel can claim exactness rather than closeness.",
    )


# --------------------------------------------------------------------------
# 18. Which causal tiles have to be computed at all
# --------------------------------------------------------------------------


def fig_causal_tiles() -> None:
    d = Diagram(96, caption_lines=6)

    d.note(50, 94, "queries 0-255 against keys 0-255, in 64 x 64 tiles",
           ha="center", va="top", scale=0.84, italic=True)

    d.note(20, 84, "KV tile", ha="right", scale=0.80, color=SOFT)
    for j in range(4):
        d.note(28.5 + j * 14, 84, str(j), ha="center", scale=0.80, color=SOFT)

    for i in range(4):
        y = 74 - i * 12
        d.lane(y, f"Q tile {i}", x=20)
        for j in range(4):
            x0 = 22 + j * 14
            if j < i:
                kind, label = "alt", "compute"
            elif j == i:
                kind, label = "warn", "mask"
            else:
                kind, label = "inert", "skip"
            d.span(x0, x0 + 13, y, h=11, kind=kind, label=label)

    for y, kind, text in [
        (24, "alt", "6 tiles lie entirely in the past — compute them with no mask at all"),
        (16, "warn", "4 tiles straddle the diagonal — compute, then apply a triangular mask"),
        (8, "inert", "6 tiles lie entirely in the future — skip before touching them"),
    ]:
        d.span(10, 18, y, h=7, kind=kind)
        d.note(21, y, text, ha="left", scale=0.80)

    d.finish(
        "attn-causal-tiles.svg",
        "Causal masking at the tile level, for the exact shape the lab uses. Of the 16 query-tile /\n"
        "key-tile pairs, 6 need no mask, 4 need a triangular one, and 6 need not be computed at all. A\n"
        "masked score contributes e^-inf = 0 to both running statistics, so a fully masked tile changes\n"
        "nothing, and computing it in order to discard it is pure waste. That third group is why causal\n"
        "attention is cheaper rather than merely more restricted, and it is what the lab's\n"
        "tiles_computed and tiles_skipped counters are checking.",
    )


# --------------------------------------------------------------------------
# 19. Associativity buys a second evaluation order
# --------------------------------------------------------------------------


def fig_merge_orders() -> None:
    d = Diagram(96, caption_lines=5)

    d.note(3, 94, "SEQUENTIAL  —  one worker streams the tiles in order", ha="left", va="top", scale=0.80)
    chain = d.row(78, 2, [("tile 1", None, "op"), ("tile 2", None, "op"),
                          ("tile 3", None, "op"), ("tile 4", None, "op")],
                  w=17, gap=3, h=13)
    res1 = d.box(91, 78, "(m, l, O)", w=20, h=13, kind="key")
    d.arrow(chain[-1], res1)
    d.note(50, 66, "state carried left to right; four steps, one worker, one tile of memory",
           ha="center", scale=0.80, italic=True)

    d.note(3, 58, "TREE  —  four workers on disjoint key ranges, merged pairwise",
           ha="left", va="top", scale=0.80)
    leaves = d.row(42, 6, [("range 1", None, "op"), ("range 2", None, "op"),
                           ("range 3", None, "op"), ("range 4", None, "op")],
                   w=18, gap=4, h=13, arrows=False)
    mid = [d.box(26, 24, "merge", w=24, h=12, kind="alt"),
           d.box(70, 24, "merge", w=24, h=12, kind="alt")]
    for leaf, node in zip(leaves, [mid[0], mid[0], mid[1], mid[1]]):
        d.arrow(leaf, node)
    root = d.box(48, 8, "(m, l, O)", w=30, h=12, kind="key")
    for node in mid:
        d.arrow(node, root)

    d.finish(
        "attn-merge-orders.svg",
        "The merge of two partial (m, l, O) triples is associative, so the tiles can be combined in any\n"
        "order — and an associative combine is a reduction, which does not have to run left to right.\n"
        "Streaming sequentially is what saves memory during prefill. Splitting the key range across many\n"
        "workers and merging their partials is what saves latency during decode, where a single query\n"
        "row leaves nothing else to parallelize over. Same three lines of algebra, two different kernels.",
    )


# --------------------------------------------------------------------------
# 20. FlashAttention-2's work partitioning: which axis gets cut
# --------------------------------------------------------------------------


def fig_warp_partition() -> None:
    d = Diagram(78, caption_lines=4)

    d.note(3, 76, "FLASHATTENTION-1  —  warps split the keys", ha="left", va="top", scale=0.80)
    d.note(52, 76, "FLASHATTENTION-2  —  warps split the queries", ha="left", va="top", scale=0.80)

    for k in range(4):
        x0 = 8 + k * 9
        d.span(x0, x0 + 9, 54, h=24, kind="op", label=f"w{k}")
    for k in range(4):
        d.span(56, 92, 63 - k * 6, h=6, kind="op", label=f"warp {k}")

    d.note(26, 39, "one (Q tile x KV tile) block of scores", ha="center", scale=0.80, color=SOFT)
    d.note(74, 39, "the same block, cut the other way", ha="center", scale=0.80, color=SOFT)

    d.box(25, 24, "every warp touches every query row", w=46, h=20, kind="warn",
          sub="so each holds a partial output: write it\nto shared memory, synchronize, combine")
    d.box(75, 24, "every warp owns whole query rows", w=46, h=20, kind="alt",
          sub="so nothing needs combining: no partials,\nno shared memory, no cross-warp barrier")

    d.note(50, 4, "Same math, same tiles, same FLOP count. The only change is which axis of the block is cut,\n"
                   "and it deletes a synchronization from the innermost loop.",
           ha="center", scale=0.80, italic=True)

    d.finish(
        "attn-warp-partition.svg",
        "FlashAttention-2's work partitioning, which is a scheduling change rather than an algorithmic\n"
        "one. Splitting the key range gives every warp a partial result for all the query rows, so the\n"
        "warps must exchange partials through shared memory and wait for each other. Splitting the query\n"
        "rows gives every warp a slice of the output it owns outright, and the exchange disappears.",
    )



if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_group_size_error()
    fig_kv_vs_weights()
    fig_specdec_optimal_k()
    fig_tp_decode_scaling()
    fig_moe_decode_intensity()
    fig_latency_vs_load()

    # Block diagrams — the flow pictures, drawn on the shared toolkit.
    fig_decode_journey()
    fig_prefill_vs_decode()
    fig_int4_pipeline()
    fig_lora_paths()
    fig_flash_dataflow()
    fig_paged_kv()
    fig_scheduler_loop()
    fig_specdec_dataflow()
    fig_tp_block()
    fig_sequence_packing()
    fig_online_softmax_worked()
    fig_causal_tiles()
    fig_merge_orders()
    fig_warp_partition()
