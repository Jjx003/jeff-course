#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Getting Hired at an AI Lab course.

Run with:

    uv run tools/course-figures/ai_lab_interview_figures.py

Figures are written as SVG into `static/courses/ai-lab-interviews/`.

Every number plotted below is computed here from the same closed-form model the
corresponding course module states in prose, so a figure and its module text
cannot drift apart. Nothing is traced from a paper; where a course module wants
a picture from a paper whose license does not permit redistribution, it links to
the paper instead. See ATTRIBUTION.md in the output directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "ai-lab-interviews"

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
TEAL = "#0d9488"
PINK = "#db2777"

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
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    # A Diagram places its axes itself; tight_layout cannot lay out an
    # equal-aspect axes whose contents are all in data coordinates.
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# 1. Why scaled dot-product attention divides by sqrt(d_k)
# --------------------------------------------------------------------------


def fig_softmax_scaling() -> None:
    rng = np.random.default_rng(0)
    head_dims = np.array([8, 16, 32, 64, 128, 256])
    trials = 4000

    unscaled_std, scaled_std = [], []
    unscaled_maxp, scaled_maxp = [], []
    unscaled_grad, scaled_grad = [], []

    for d in head_dims:
        q = rng.standard_normal((trials, d))
        k = rng.standard_normal((trials, 64, d))
        logits = np.einsum("td,tkd->tk", q, k)

        for scale, std_acc, maxp_acc, grad_acc in (
            (1.0, unscaled_std, unscaled_maxp, unscaled_grad),
            (1.0 / np.sqrt(d), scaled_std, scaled_maxp, scaled_grad),
        ):
            z = logits * scale
            std_acc.append(z.std())
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            maxp_acc.append(p.max(axis=1).mean())
            # Softmax Jacobian diagonal p(1-p): the gradient signal that
            # vanishes once one entry dominates.
            grad_acc.append((p * (1.0 - p)).sum(axis=1).mean())

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))

    axes[0].plot(head_dims, unscaled_std, "o-", color=RED, label="no scaling")
    axes[0].plot(head_dims, scaled_std, "o-", color=BLUE, label="divide by $\\sqrt{d_k}$")
    axes[0].plot(head_dims, np.sqrt(head_dims), ":", color=MUTED, label="$\\sqrt{d_k}$")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log", base=2)
    axes[0].set_xlabel("head dimension $d_k$")
    axes[0].set_ylabel("std. dev. of attention logits")
    axes[0].set_title("Logit scale grows as $\\sqrt{d_k}$")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].plot(head_dims, unscaled_maxp, "o-", color=RED, label="no scaling")
    axes[1].plot(head_dims, scaled_maxp, "o-", color=BLUE, label="divide by $\\sqrt{d_k}$")
    axes[1].set_xscale("log", base=2)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("head dimension $d_k$")
    axes[1].set_ylabel("mean max softmax probability")
    axes[1].set_title("Unscaled softmax saturates")
    axes[1].legend(frameon=False, fontsize=9)

    axes[2].plot(head_dims, unscaled_grad, "o-", color=RED, label="no scaling")
    axes[2].plot(head_dims, scaled_grad, "o-", color=BLUE, label="divide by $\\sqrt{d_k}$")
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("head dimension $d_k$")
    axes[2].set_ylabel("$\\sum_j p_j(1-p_j)$")
    axes[2].set_title("...and its gradient vanishes")
    axes[2].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "attn-softmax-scaling.svg",
        "Simulated, 4000 trials per point, 64 keys, i.i.d. standard-normal queries and keys.\n"
        "The dot product of two unit-variance vectors of length $d_k$ has standard deviation $\\sqrt{d_k}$, so\n"
        "without the $1/\\sqrt{d_k}$ factor a larger head dimension pushes softmax into saturation and kills the gradient.",
    )


# --------------------------------------------------------------------------
# 2. The causal mask, and why it goes before the softmax
# --------------------------------------------------------------------------


def fig_causal_mask() -> None:
    rng = np.random.default_rng(1)
    seq = 12
    scores = rng.standard_normal((seq, seq)) * 1.2
    allowed = np.tril(np.ones((seq, seq), dtype=bool))

    def softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    correct = softmax(np.where(allowed, scores, -np.inf))
    wrong = softmax(scores) * allowed  # masked AFTER the softmax

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2))

    axes[0].imshow(allowed, cmap="Blues", vmin=0, vmax=1.4, interpolation="nearest")
    axes[0].set_title("Causal mask: `tril`, diagonal included")
    axes[0].set_xlabel("key position $j$")
    axes[0].set_ylabel("query position $i$")
    axes[0].grid(False)

    axes[1].imshow(correct, cmap="Blues", interpolation="nearest")
    axes[1].set_title("Mask before softmax (correct)")
    axes[1].set_xlabel("key position $j$")
    axes[1].grid(False)

    axes[2].plot(np.arange(seq), correct.sum(axis=1), "o-", color=BLUE, label="mask before softmax")
    axes[2].plot(np.arange(seq), wrong.sum(axis=1), "o-", color=RED, label="mask after softmax")
    axes[2].axhline(1.0, color=MUTED, ls=":", lw=1)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_xlabel("query position $i$")
    axes[2].set_ylabel("row sum of attention weights")
    axes[2].set_title("Masking after softmax breaks normalization")
    axes[2].legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "attn-causal-mask.svg",
        "Random scores, seq 12. Masking before the softmax lets it normalize over exactly the allowed keys, so every row sums to 1.\n"
        "Zeroing probabilities afterwards leaves early rows summing to far less than 1, shrinking the output by an amount that\n"
        "depends on position — a bug that trains, but badly.",
    )


# --------------------------------------------------------------------------
# 3. RoPE: the frequency ladder and the relative-position property
# --------------------------------------------------------------------------


def fig_rope() -> None:
    head_dim = 64
    base = 10000.0
    positions = np.arange(0, 96)
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2) / head_dim))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))

    for idx, colour in zip([0, 3, 8, 16, 28], [RED, ORANGE, GREEN, BLUE, VIOLET]):
        wavelength = 2 * np.pi / inv_freq[idx]
        angle = positions * inv_freq[idx]
        axes[0].plot(positions, np.cos(angle), color=colour, lw=1.5,
                     label=f"pair {idx} ($\\lambda$ = {wavelength:.0f})")
    axes[0].set_ylim(-1.08, 2.05)
    axes[0].set_xlabel("token position $m$")
    axes[0].set_ylabel("$\\cos(m\\theta_i)$")
    axes[0].set_title("A geometric ladder of rotation speeds")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")

    axes[1].plot(np.arange(len(inv_freq)), 2 * np.pi / inv_freq, "o-", color=BLUE)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("channel pair index $i$")
    axes[1].set_ylabel("wavelength (tokens)")
    axes[1].set_title("Low pairs encode local, high pairs global")

    rng = np.random.default_rng(2)
    q = rng.standard_normal(head_dim)
    k = rng.standard_normal(head_dim)

    def rotate(x, pos):
        angle = pos * inv_freq
        x1, x2 = x[0::2], x[1::2]
        out = np.empty_like(x)
        out[0::2] = x1 * np.cos(angle) - x2 * np.sin(angle)
        out[1::2] = x1 * np.sin(angle) + x2 * np.cos(angle)
        return out

    offsets = np.arange(0, 64)
    for m0, colour, marker in ((0, BLUE, "o"), (37, GREEN, "s"), (128, VIOLET, "^")):
        scores = [rotate(q, m0 + d) @ rotate(k, m0) for d in offsets]
        axes[2].plot(offsets, scores, marker, color=colour, ms=3.2, label=f"$n = {m0}$")
    axes[2].set_xlabel("relative offset $m - n$")
    axes[2].set_ylabel("$q_m \\cdot k_n$")
    axes[2].set_title("The score depends only on $m-n$")
    axes[2].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "rope-frequencies.svg",
        "head_dim 64, base 10000. Right: the same query and key vectors placed at three different absolute positions,\n"
        "swept over relative offset. All three curves coincide exactly, because a rotation by $m$ against a rotation by $n$\n"
        "leaves a rotation by $m-n$. Absolute position enters the computation; only relative position survives into the score.",
    )


# --------------------------------------------------------------------------
# 4. Where the parameters live
# --------------------------------------------------------------------------


def fig_param_breakdown() -> None:
    configs = [
        ("GPT-2 small\n124M", 12, 768, 50257, True),
        ("GPT-2 XL\n1.5B", 48, 1600, 50257, True),
        ("Llama-2 7B", 32, 4096, 32000, False),
        ("Llama-2 70B", 80, 8192, 32000, False),
    ]

    labels, attn, ffn, embed = [], [], [], []
    for name, layers, d, vocab, tied in configs:
        labels.append(name)
        attn.append(4 * layers * d * d)
        ffn.append(8 * layers * d * d)
        embed.append(vocab * d * (1 if tied else 2))

    attn = np.array(attn, dtype=float)
    ffn = np.array(ffn, dtype=float)
    embed = np.array(embed, dtype=float)
    total = attn + ffn + embed

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))

    x = np.arange(len(labels))
    axes[0].bar(x, attn / 1e9, color=BLUE, label="attention  $4Ld^2$")
    axes[0].bar(x, ffn / 1e9, bottom=attn / 1e9, color=VIOLET, label="FFN  $8Ld^2$")
    axes[0].bar(x, embed / 1e9, bottom=(attn + ffn) / 1e9, color=AMBER, label="embeddings  $Vd$")
    axes[0].set_xticks(x, labels, fontsize=9)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("parameters (billions, log scale)")
    axes[0].set_title("$N \\approx 12Ld^2 + Vd$")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].bar(x, 100 * embed / total, color=AMBER)
    for xi, frac in zip(x, 100 * embed / total):
        axes[1].text(xi, frac + 1.2, f"{frac:.0f}%", ha="center", fontsize=9, color=INK)
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_ylabel("embeddings as % of parameters")
    axes[1].set_ylim(0, 45)
    axes[1].set_title("Why weight tying matters at small scale only")

    _finish(
        fig,
        "params-breakdown.svg",
        "Computed from $12Ld^2 + Vd$ using each model's published layer count, model dimension and vocabulary. GPT-2 ties its\n"
        "output head to the embedding, so its embedding term is counted once. The estimate lands within a few percent of the\n"
        "published totals; the gap is GQA, the exact SwiGLU hidden size, and norm parameters.",
    )


# --------------------------------------------------------------------------
# 5. KV cache: the reason GQA exists
# --------------------------------------------------------------------------


def fig_kv_cache() -> None:
    layers, head_dim, q_heads, dtype_bytes = 80, 128, 64, 2
    tp_degree = 2  # 140 GB of bf16 weights does not fit on one 80 GB card
    weights_per_gpu_gb = 70 * 2 / tp_degree
    hbm_gb = 80
    headroom_gb = hbm_gb - weights_per_gpu_gb  # 10 GB

    contexts = np.array([2048, 4096, 8192, 16384, 32768, 65536, 131072])
    variants = (("MHA (64 KV heads)", 64, RED), ("GQA (8 KV heads)", 8, BLUE), ("MQA (1 KV head)", 1, GREEN))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    for label, kv_heads, colour in variants:
        gb = 2 * kv_heads * head_dim * dtype_bytes * layers * contexts / 1e9
        axes[0].plot(contexts, gb, "o-", color=colour, label=label)
    axes[0].axhline(headroom_gb, color=MUTED, ls="--", lw=1.2)
    axes[0].text(2300, headroom_gb * 1.15, "HBM left per GPU after weights (2-way TP)", fontsize=8.5, color=MUTED)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("context length (tokens)")
    axes[0].set_ylabel("KV cache per sequence (GB)")
    axes[0].set_title("Cache grows linearly in context")
    axes[0].legend(frameon=False, fontsize=9)

    batches = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    ctx = 4096
    for label, kv_heads, colour in variants:
        gb = 2 * kv_heads * head_dim * dtype_bytes * layers * ctx * batches / 1e9
        axes[1].plot(batches, gb, "o-", color=colour, label=label)
    axes[1].axhline(headroom_gb, color=MUTED, ls="--", lw=1.2)
    axes[1].text(1.2, headroom_gb * 1.15, "HBM left per GPU after weights (2-way TP)", fontsize=8.5, color=MUTED)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("concurrent sequences")
    axes[1].set_ylabel("total KV cache (GB)")
    axes[1].set_title("...and linearly in batch, at 4k context")
    axes[1].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "kv-cache-growth.svg",
        "Llama-2-70B geometry: 80 layers, head_dim 128, 64 query heads, bf16. Cache bytes = 2 (K and V) x kv_heads x head_dim x\n"
        "dtype_bytes x layers x tokens. The 140 GB of weights do not fit on one 80 GB card at all, so the dashed line is the per-GPU\n"
        "headroom in a two-way tensor-parallel deployment: 80 GB minus 70 GB of weights, leaving 10 GB for cache. GQA is what makes\n"
        "the batch sizes serving needs affordable.",
    )


# --------------------------------------------------------------------------
# 6. Training memory: where the bytes actually go
# --------------------------------------------------------------------------


def fig_training_memory() -> None:
    params_b = 7.0
    strategies = [
        ("fp32 + Adam", 4, 4, 8, 1.0),
        ("bf16 mixed +\nfp32 master", 6, 2, 8, 1.0),
        ("+ 8-bit Adam", 6, 2, 2, 1.0),
        ("+ activation\ncheckpointing", 6, 2, 2, 0.25),
        ("LoRA (r=16)\nfrozen base", 2, 0.001, 0.004, 0.4),
    ]

    labels = [s[0] for s in strategies]
    weights = np.array([s[1] * params_b for s in strategies])
    grads = np.array([s[2] * params_b for s in strategies])
    optim = np.array([s[3] * params_b for s in strategies])
    acts = np.array([s[4] * 24.0 for s in strategies])

    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    x = np.arange(len(labels))
    ax.bar(x, weights, color=BLUE, label="weights (+ master copy)")
    ax.bar(x, grads, bottom=weights, color=TEAL, label="gradients")
    ax.bar(x, optim, bottom=weights + grads, color=VIOLET, label="optimizer state")
    ax.bar(x, acts, bottom=weights + grads + optim, color=AMBER, label="activations")
    ax.axhline(80, color=RED, ls="--", lw=1.3)
    ax.text(len(labels) - 0.45, 83, "one 80 GB GPU", fontsize=9, color=RED, ha="right")

    totals = weights + grads + optim + acts
    for xi, total in zip(x, totals):
        ax.text(xi, total + 3, f"{total:.0f} GB", ha="center", fontsize=9.5, color=INK)

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("memory (GB)")
    ax.set_ylim(0, max(totals) * 1.22)
    ax.set_title("Training a 7B model: what each trick buys")
    ax.legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "training-memory.svg",
        "7B parameters. Weights, gradients and optimizer state are exact bytes-per-parameter arithmetic; the activation term is a\n"
        "24 GB reference figure for a moderate batch and sequence length, scaled by each strategy. Note that bf16 mixed precision\n"
        "does not reduce total memory much on its own — it buys throughput. The optimizer state is the first thing worth attacking.",
    )


# --------------------------------------------------------------------------
# 7. Learning-rate schedules
# --------------------------------------------------------------------------


def fig_lr_schedules() -> None:
    steps = np.arange(0, 100_000)
    peak, warmup, final_frac = 3e-4, 2000, 0.1

    def cosine(t):
        lr = np.where(t < warmup, peak * t / warmup, 0.0)
        prog = np.clip((t - warmup) / (steps[-1] - warmup), 0, 1)
        decayed = peak * (final_frac + (1 - final_frac) * 0.5 * (1 + np.cos(np.pi * prog)))
        return np.where(t < warmup, lr, decayed)

    def wsd(t, decay_frac=0.2):
        decay_start = steps[-1] * (1 - decay_frac)
        out = np.where(t < warmup, peak * t / warmup, peak)
        tail = np.clip((t - decay_start) / (steps[-1] - decay_start), 0, 1)
        return np.where(t >= decay_start, peak * (1 - tail) + peak * final_frac * tail, out)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))

    axes[0].plot(steps, cosine(steps) * 1e4, color=BLUE, label="warmup + cosine")
    axes[0].plot(steps, wsd(steps) * 1e4, color=GREEN, label="warmup-stable-decay")
    axes[0].plot(steps, np.full_like(steps, peak, dtype=float) * 1e4, ls=":", color=MUTED, label="constant")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("learning rate ($\\times 10^{-4}$)")
    axes[0].set_title("Schedules in use today")
    axes[0].legend(frameon=False, fontsize=9)

    zoom = steps[:6000]
    axes[1].plot(zoom, cosine(zoom) * 1e4, color=BLUE)
    axes[1].axvline(warmup, color=RED, ls="--", lw=1.2)
    axes[1].text(warmup * 1.15, peak * 1e4 * 0.35, "warmup ends", fontsize=9, color=RED)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("learning rate ($\\times 10^{-4}$)")
    axes[1].set_title("Warmup: the first 2k steps")

    _finish(
        fig,
        "lr-schedules.svg",
        "Peak $3\\times10^{-4}$, 2000 warmup steps, cosine decay to 10% of peak. Warmup exists because Adam's second-moment estimate is\n"
        "unreliable early — a full-size step on a near-zero $v$ produces an enormous update. Warmup-stable-decay holds the peak and\n"
        "collapses only at the end, which lets you branch a run at any point without having committed to a total step count.",
    )


# --------------------------------------------------------------------------
# 8. Scaling laws: the compute-optimal frontier
# --------------------------------------------------------------------------


def fig_scaling_laws() -> None:
    # Hoffmann et al. parametric form: L(N, D) = E + A/N^alpha + B/D^beta
    E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28

    def loss(n, d):
        return E + A / n**alpha + B / d**beta

    budgets = np.logspace(19, 24, 40)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    ns = np.logspace(8, 12, 300)
    for budget, colour in zip([1e20, 1e21, 1e22, 1e23], [AMBER, ORANGE, BLUE, VIOLET]):
        ds = budget / (6 * ns)
        ls = loss(ns, ds)
        axes[0].plot(ns, ls, color=colour, lw=1.5, label=f"C = {budget:.0e} FLOPs")
        best = np.argmin(ls)
        axes[0].plot(ns[best], ls[best], "o", color=colour, ms=7)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("parameters $N$")
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(1.6, 4.0)
    axes[0].set_title("At a fixed budget, loss is U-shaped in model size")
    axes[0].legend(frameon=False, fontsize=8.5)

    opt_n, opt_d = [], []
    for budget in budgets:
        ds = budget / (6 * ns)
        best = np.argmin(loss(ns, ds))
        opt_n.append(ns[best])
        opt_d.append(ds[best])
    opt_n = np.array(opt_n)
    opt_d = np.array(opt_d)

    axes[1].plot(budgets, opt_d / opt_n, color=BLUE, lw=1.8,
                 label="optimum of the published parametric fit")
    axes[1].axhline(20, color=GREEN, ls="--", lw=1.5,
                    label="the paper's own headline: 20 tokens/param")
    # Real deployed models, computed from published token counts.
    deployed = [
        ("Llama-2-70B", 2.0e12 / 70e9),
        ("Llama-3-70B", 15e12 / 70e9),
        ("Llama-2-7B", 2.0e12 / 7e9),
        ("Llama-3-8B", 15e12 / 8e9),
    ]
    for i, (name, ratio) in enumerate(deployed):
        axes[1].plot(6e23, ratio, "o", color=ORANGE, ms=7)
        axes[1].annotate(name, (6e23, ratio), textcoords="offset points",
                         xytext=(-6, 4 if i % 2 == 0 else -12), fontsize=7.5,
                         color=ORANGE, ha="right")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_ylim(5, 3000)
    axes[1].set_xlabel("training compute $C$ (FLOPs)")
    axes[1].set_ylabel("tokens per parameter $D/N$")
    axes[1].set_title("Deployed models train far past any optimum")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    _finish(
        fig,
        "scaling-laws.svg",
        "Loss curves from the Hoffmann et al. (2022) parametric fit $L = 1.69 + 406.4/N^{0.34} + 410.7/D^{0.28}$, with $C = 6ND$.\n"
        "Left: the experiment that produced Chinchilla — sweep model size at fixed compute and read off the minimum. Right: note that the\n"
        "published fit's own optimum (blue) runs from about 30 to 95 tokens per parameter and never meets the paper's 20:1 headline (green).\n"
        "That inconsistency in the published Approach-3 constants is real and documented; the 20:1 rule comes from the paper's other two\n"
        "methods. Either way, deployed models (orange) sit far above both, because the cost that matters to them is inference, not training.",
    )


# --------------------------------------------------------------------------
# 9. Prefill vs decode: why generation is memory-bound
# --------------------------------------------------------------------------


def fig_arithmetic_intensity() -> None:
    # H100 SXM: ~990 TFLOP/s bf16 dense, ~3.35 TB/s HBM.
    peak_flops = 990e12
    bandwidth = 3.35e12
    ridge = peak_flops / bandwidth

    intensity = np.logspace(-1, 4, 400)
    attainable = np.minimum(peak_flops, bandwidth * intensity) / 1e12

    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    ax.plot(intensity, attainable, color=INK, lw=2)
    ax.axvline(ridge, color=MUTED, ls=":", lw=1.2)
    ax.text(ridge * 1.15, 4, f"ridge point\n{ridge:.0f} FLOP/byte", fontsize=9, color=MUTED)

    points = [
        ("decode, batch 1", 1.0, GREEN),
        ("decode, batch 8", 8.0, TEAL),
        ("decode, batch 64", 64.0, BLUE),
        ("decode, batch 256", 256.0, VIOLET),
        ("prefill (2k tokens)", 2048.0, RED),
    ]
    for label, oi, colour in points:
        y = min(peak_flops, bandwidth * oi) / 1e12
        ax.plot(oi, y, "o", color=colour, ms=9)
        ax.annotate(
            f"{label}\n{100 * y / (peak_flops / 1e12):.3g}% of peak",
            (oi, y),
            textcoords="offset points",
            xytext=(8, -22),
            fontsize=8.5,
            color=colour,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte read)")
    ax.set_ylabel("attainable throughput (TFLOP/s)")
    ax.set_title("Roofline: decoding lives on the memory-bound slope")
    ax.set_ylim(1, 2000)

    _finish(
        fig,
        "roofline-decode.svg",
        "H100 SXM figures: ~990 TFLOP/s dense bf16, ~3.35 TB/s HBM, giving a ridge point near 295 FLOP/byte. During decoding you read\n"
        "every weight to produce one token per sequence, so arithmetic intensity is roughly the batch size. This single plot is the\n"
        "argument for continuous batching, for GQA, for weight-only quantization, and for speculative decoding all at once.",
    )


# --------------------------------------------------------------------------
# 10. Sampling: what temperature, top-k and top-p actually do
# --------------------------------------------------------------------------


def fig_sampling() -> None:
    rng = np.random.default_rng(7)
    vocab = 40
    logits = np.sort(rng.standard_normal(vocab) * 2.2)[::-1]

    def softmax(z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    base = softmax(logits)
    idx = np.arange(vocab)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))

    for temp, colour in ((0.5, BLUE), (1.0, INK), (1.5, ORANGE)):
        axes[0].plot(idx, softmax(logits / temp), "o-", ms=3, color=colour, label=f"T = {temp}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("token rank")
    axes[0].set_ylabel("probability")
    axes[0].set_title("Temperature rescales the logits")
    axes[0].legend(frameon=False, fontsize=9)

    for k, colour in ((5, GREEN), (20, BLUE)):
        p = base.copy()
        p[k:] = 0
        p = p / p.sum()
        axes[1].plot(idx, np.where(p > 0, p, np.nan), "o-", ms=3, color=colour, label=f"top-k, k = {k}")
    axes[1].plot(idx, base, ":", color=MUTED, label="unmodified")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("token rank")
    axes[1].set_title("Top-k truncates at a fixed count")
    axes[1].legend(frameon=False, fontsize=9)

    cum = np.cumsum(base)
    for top_p, colour in ((0.9, VIOLET), (0.95, PINK)):
        keep = int(np.searchsorted(cum, top_p) + 1)
        p = base.copy()
        p[keep:] = 0
        p = p / p.sum()
        axes[2].plot(idx, np.where(p > 0, p, np.nan), "o-", ms=3, color=colour, label=f"top-p = {top_p} ({keep} tokens)")
    axes[2].plot(idx, base, ":", color=MUTED, label="unmodified")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("token rank")
    axes[2].set_title("Top-p truncates at a fixed mass")
    axes[2].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "sampling-strategies.svg",
        "One synthetic next-token distribution over 40 tokens, log scale. Temperature reshapes the whole distribution; top-k and top-p\n"
        "truncate it. The reason top-p is usually preferred: a fixed k is too permissive when the model is confident and too restrictive\n"
        "when it is not, whereas nucleus sampling adapts its cutoff to the shape of each distribution.",
    )


# --------------------------------------------------------------------------
# 11. Floating-point formats
# --------------------------------------------------------------------------


def fig_precision_formats() -> None:
    formats = [
        ("fp32", 1, 8, 23, 3.4e38, 1.2e-7),
        ("tf32", 1, 8, 10, 3.4e38, 9.8e-4),
        ("bf16", 1, 8, 7, 3.4e38, 7.8e-3),
        ("fp16", 1, 5, 10, 6.5e4, 9.8e-4),
        ("fp8 E4M3", 1, 4, 3, 4.48e2, 1.25e-1),
        ("fp8 E5M2", 1, 5, 2, 5.7344e4, 2.5e-1),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    ax = axes[0]
    for row, (name, sign, exp, mant, _, _) in enumerate(formats):
        y = len(formats) - row - 1
        ax.add_patch(mpatches.Rectangle((0, y - 0.32), sign, 0.64, facecolor=MUTED, edgecolor=BG))
        ax.add_patch(mpatches.Rectangle((sign, y - 0.32), exp, 0.64, facecolor=RED, edgecolor=BG))
        ax.add_patch(mpatches.Rectangle((sign + exp, y - 0.32), mant, 0.64, facecolor=BLUE, edgecolor=BG))
        ax.text(-0.8, y, name, ha="right", va="center", fontsize=10, color=INK)
        ax.text(sign + exp / 2, y, f"{exp}", ha="center", va="center", fontsize=9, color="white")
        if mant >= 2:
            ax.text(sign + exp + mant / 2, y, f"{mant}", ha="center", va="center", fontsize=9, color="white")
    ax.set_xlim(-7, 33)
    ax.set_ylim(-0.8, len(formats) - 0.2)
    ax.set_yticks([])
    ax.set_xlabel("bits")
    ax.set_title("Exponent bits set range; mantissa bits set precision")
    ax.grid(False)
    ax.legend(
        handles=[
            mpatches.Patch(color=MUTED, label="sign"),
            mpatches.Patch(color=RED, label="exponent"),
            mpatches.Patch(color=BLUE, label="mantissa"),
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )

    ax = axes[1]
    names = [f[0] for f in formats]
    maxes = np.array([f[4] for f in formats])
    eps = np.array([f[5] for f in formats])
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.18, np.log10(maxes), height=0.34, color=RED, label="$\\log_{10}$ max value")
    ax.barh(y - 0.18, -np.log10(eps), height=0.34, color=BLUE, label="decimal digits of precision")
    ax.set_yticks(y, names, fontsize=10)
    ax.set_xlabel("orders of magnitude")
    ax.set_title("bf16 trades precision for fp32's range")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "precision-formats.svg",
        "bf16 and fp32 share an 8-bit exponent, so a bf16 cast never overflows where fp32 would not — which is exactly why bf16 replaced\n"
        "fp16 for training and why loss scaling became unnecessary. fp16's 5-bit exponent tops out at 65504, and gradients underflow long\n"
        "before that. The price of bf16 is 7 mantissa bits, which is why norms and reductions are still computed in fp32.",
    )


# --------------------------------------------------------------------------
# 12. Speculative decoding: expected speedup
# --------------------------------------------------------------------------


def fig_speculative() -> None:
    gammas = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    alphas = [0.6, 0.7, 0.8, 0.9]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))

    for alpha, colour in zip(alphas, [AMBER, ORANGE, BLUE, VIOLET]):
        expected = (1 - alpha ** (gammas + 1)) / (1 - alpha)
        axes[0].plot(gammas, expected, "o-", color=colour, label=f"acceptance $\\alpha$ = {alpha}")
    axes[0].plot(gammas, gammas + 1, ":", color=MUTED, label="perfect drafting")
    axes[0].set_xlabel("draft length $\\gamma$")
    axes[0].set_ylabel("expected tokens per verify step")
    axes[0].set_title("Diminishing returns from longer drafts")
    axes[0].legend(frameon=False, fontsize=9)

    # Wall-clock speedup with a draft model costing c times the target step.
    for cost, colour in zip([0.05, 0.1, 0.2, 0.3], [GREEN, TEAL, BLUE, RED]):
        alpha = 0.8
        expected = (1 - alpha ** (gammas + 1)) / (1 - alpha)
        speedup = expected / (1 + cost * gammas)
        axes[1].plot(gammas, speedup, "o-", color=colour, label=f"draft cost = {cost:.0%} of target")
        best = int(np.argmax(speedup))
        axes[1].plot(gammas[best], speedup[best], "*", color=colour, ms=14)
    axes[1].axhline(1.0, color=MUTED, ls=":", lw=1)
    axes[1].set_xlabel("draft length $\\gamma$")
    axes[1].set_ylabel("wall-clock speedup")
    axes[1].set_title("Optimal $\\gamma$ at $\\alpha = 0.8$ (stars)")
    axes[1].legend(frameon=False, fontsize=8.5)

    _finish(
        fig,
        "speculative-decoding.svg",
        "Left: with per-token acceptance probability $\\alpha$, a draft of length $\\gamma$ yields $(1-\\alpha^{\\gamma+1})/(1-\\alpha)$ tokens per verification\n"
        "step in expectation — one rejection ends the run, so the tail is geometric. Right: dividing by the draft's own cost gives the\n"
        "wall-clock picture, and an optimal draft length that is short. Speculative decoding leaves the output distribution exactly unchanged.",
    )


# --------------------------------------------------------------------------
# 13. Post-training: the family tree of preference methods
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# 14. Tokenization: what a vocabulary size buys
# --------------------------------------------------------------------------


def fig_tokenizer_tradeoff() -> None:
    vocabs = np.array([1_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000])
    # Heaps/Zipf-flavoured model: compression improves sublinearly in vocab size.
    bytes_per_token = 1.6 + 2.9 * (1 - np.exp(-np.log(vocabs / 500) / 3.1))

    d_models = [(768, "small, d=768"), (4096, "7B, d=4096"), (8192, "70B, d=8192")]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    axes[0].plot(vocabs, bytes_per_token, "o-", color=BLUE)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("vocabulary size")
    axes[0].set_ylabel("bytes per token (compression)")
    axes[0].set_title("Compression improves with sharply diminishing returns")
    axes[0].annotate("most models sit here", (32_000, bytes_per_token[4]), textcoords="offset points",
                     xytext=(-30, -34), fontsize=9, color=MUTED,
                     arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))

    for d, label in d_models:
        embed_params = vocabs * d * 2 / 1e6
        axes[1].plot(vocabs, embed_params, "o-", label=label)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("vocabulary size")
    axes[1].set_ylabel("embedding + output head (M params)")
    axes[1].set_title("...and the cost is paid in embedding parameters")
    axes[1].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "tokenizer-tradeoff.svg",
        "Left: an illustrative compression curve with the sublinear shape BPE actually exhibits — doubling the vocabulary buys steadily less.\n"
        "Right: exact parameter arithmetic for an untied embedding and output head. A bigger vocabulary means fewer tokens per document\n"
        "(cheaper training and inference per character) but more embedding parameters and a larger, slower softmax.",
    )



# --------------------------------------------------------------------------
# 15. KV cache schemes: how MLA differs from head-sharing
# --------------------------------------------------------------------------


def fig_kv_cache_schemes() -> None:
    """MHA/GQA/MQA all shrink the cache by sharing heads; MLA compresses instead."""
    n_heads, head_dim, layers = 128, 128, 61  # DeepSeek-V3 geometry
    kv_lora_rank, rope_dim = 512, 64

    schemes = [
        ("MHA\n128 KV heads", 2 * n_heads * head_dim, RED),
        ("GQA-8\n8 KV heads", 2 * 8 * head_dim, BLUE),
        ("MQA\n1 KV head", 2 * 1 * head_dim, GREEN),
        ("MLA\n512 latent + 64 RoPE", kv_lora_rank + rope_dim, VIOLET),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    labels = [s[0] for s in schemes]
    elems = np.array([s[1] for s in schemes], dtype=float)
    colours = [s[2] for s in schemes]
    bars = axes[0].bar(labels, elems, color=colours, width=0.62)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("cached elements / token / layer")
    axes[0].set_title("What one token costs the cache")
    axes[0].grid(axis="x", visible=False)
    for bar, value in zip(bars, elems):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.18,
            f"{int(value):,}\n{elems[0] / value:.0f}x smaller" if value != elems[0] else f"{int(value):,}\nbaseline",
            ha="center",
            fontsize=8.5,
            color=MUTED,
        )
    axes[0].set_ylim(top=elems.max() * 4)

    contexts = np.array([4096, 8192, 16384, 32768, 65536, 131072])
    batch, dtype_bytes = 32, 2
    for label, per_token, colour in schemes:
        gb = per_token * dtype_bytes * layers * contexts * batch / 1e9
        axes[1].plot(contexts, gb, "o-", color=colour, label=label.replace("\n", " "))
    axes[1].axhline(8 * 80, color=MUTED, ls="--", lw=1.2)
    # Below the line and clear of the legend at upper left. At book proportions
    # this panel is short, so anything sitting *on* the line collides with the
    # MHA markers that cross it.
    axes[1].text(
        20000, 8 * 80 * 0.34, "aggregate HBM, 8x H100",
        fontsize=8.5, color=MUTED,
    )
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("context length (tokens)")
    axes[1].set_ylabel("total KV cache at batch 32 (GB)")
    axes[1].set_title("Whether 32 concurrent users fit on a node")
    axes[1].legend(
        frameon=False, fontsize=8.0, loc="upper left",
        labelspacing=0.3, handlelength=1.4, borderpad=0.2, borderaxespad=0.3,
    )

    _finish(
        fig,
        "kv-cache-schemes.svg",
        "DeepSeek-V3 geometry: 61 layers, 128 query heads, head_dim 128, bf16. GQA and MQA shrink the cache by giving several query\n"
        "heads one KV head, trading a little quality for it; MLA instead caches a 512-dim latent plus a 64-dim shared RoPE key and\n"
        "reconstructs K and V on the fly, landing 57x below MHA -- MQA territory -- with no head tying and reported quality at or above\n"
        "MHA's. The dashed line is one 8xH100 node's total memory, before weights: at 128k context and batch 32, MHA wants over 25\n"
        "nodes' worth of cache and MLA fits in half of one.",
    )


# --------------------------------------------------------------------------
# 16. Sliding-window and hybrid attention
# --------------------------------------------------------------------------


def fig_attention_patterns() -> None:
    """Full causal vs sliding-window, and what a 5:1 hybrid stack does to memory."""
    n, window = 40, 10
    idx = np.arange(n)
    causal = (idx[:, None] >= idx[None, :]).astype(float)
    sliding = causal * (idx[:, None] - idx[None, :] < window)
    sink = sliding.copy()
    sink[:, :2] = causal[:, :2]  # first tokens stay attendable: attention sinks

    # No explicit wspace here: setting one makes the figure incompatible with
    # tight_layout, and the caption band _finish reserves is laid out by it.
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.75]})

    for ax, (mat, title) in zip(
        axes,
        (
            (causal, "Full causal\nevery layer"),
            (sliding, f"Sliding window\nw = {window}"),
            (sink, f"Window + 2 sinks\nw = {window}"),
        ),
    ):
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1.35, interpolation="nearest", aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("key position", fontsize=9)
        ax.set_xticks([0, n - 1])
        ax.set_yticks([0, n - 1])
        ax.grid(False)
    axes[0].set_ylabel("query position", fontsize=9)

    ax = axes[3]
    contexts = np.array([8192, 16384, 32768, 65536, 131072])
    layers, mb_per_token_layer = 48, 32 / 1000
    all_global = layers * mb_per_token_layer * contexts / 1000
    local_window = 1024
    hybrid = (layers / 6) * mb_per_token_layer * contexts / 1000 + (5 * layers / 6) * mb_per_token_layer * local_window / 1000
    ax.plot(contexts / 1000, all_global, "o-", color=RED, label="all layers global")
    ax.plot(contexts / 1000, hybrid, "o-", color=GREEN, label="5 local : 1 global, w = 1024")
    ax.set_xlabel("context length (thousands of tokens)")
    ax.set_ylabel("KV cache per sequence (GB)")
    ax.set_title("Only global layers pay for context", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.annotate(
        f"{all_global[-1] / hybrid[-1]:.1f}x less at 128k",
        xy=(contexts[-1] / 1000, hybrid[-1]),
        xytext=(44, all_global[-1] * 0.68),
        fontsize=9,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1),
    )

    _finish(
        fig,
        "attention-patterns.svg",
        "Left three: which keys a query may attend to. A sliding window makes the per-layer cache constant in context instead of linear,\n"
        "but evicting the first tokens collapses quality -- models dump surplus attention mass there -- so those slots are kept, either\n"
        "explicitly (attention sinks) or as a learned per-head sink logit. Right: a 48-layer model, 8 KV heads, head_dim 128, bf16.\n"
        "Interleaving five windowed layers per global layer, as Gemma 3 does, is what makes a 128k context affordable.",
    )


# --------------------------------------------------------------------------
# 17. fp8 scaling granularity
# --------------------------------------------------------------------------


def fig_fp8_scaling() -> None:
    """Why integer formats need fine-grained scales far more than fp8 does."""

    def e4m3(v: np.ndarray) -> np.ndarray:
        """Round to OCP e4m3: 3 mantissa bits, min subnormal 2^-9, max 448.

        Verified element-for-element against torch's float8_e4m3fn cast over
        10k values spanning subnormals, normals, and the clipping range.
        """
        v = np.clip(v, -448.0, 448.0)
        a = np.abs(v)
        nz = a > 0
        exponent = np.floor(np.log2(a, where=nz, out=np.full_like(a, -30.0)))
        exponent = np.clip(exponent, -6, 8)
        step = np.power(2.0, exponent - 3)
        return np.clip(np.round(v / step) * step, -448.0, 448.0)

    def quantise(x: np.ndarray, block: int, fmt: str) -> np.ndarray:
        out = np.empty_like(x)
        for start in range(0, x.size, block):
            chunk = x[start : start + block]
            amax = np.abs(chunk).max()
            if amax == 0:
                out[start : start + block] = chunk
            elif fmt == "fp8":
                scale = 448.0 / amax
                out[start : start + block] = e4m3(chunk * scale) / scale
            else:
                step = amax / 127.0
                out[start : start + block] = np.clip(np.round(chunk / step), -127, 127) * step
        return out

    rng = np.random.default_rng(7)
    n = 4096
    base = rng.normal(0, 1, n)
    outlier_slots = rng.choice(n, 4, replace=False)

    def error(fmt: str, block: int, mult: float) -> float:
        x = base.copy()
        x[outlier_slots] = mult
        q = quantise(x, block, fmt)
        ordinary = np.abs(x) < 10  # fidelity of the values carrying the signal
        return float((np.abs(q - x)[ordinary] / np.abs(x)[ordinary]).mean() * 100)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    blocks = [(n, "per-tensor"), (512, "512"), (128, "128"), (32, "32")]
    xs = np.arange(len(blocks))
    for fmt, colour, label in (("int8", RED, "int8 (fixed step)"), ("fp8", BLUE, "fp8 e4m3 (4 exponent bits)")):
        axes[0].plot(xs, [error(fmt, b, 100) for b, _ in blocks], "o-", color=colour, label=label)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([lbl for _, lbl in blocks])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("scaling block size (elements per scale)")
    axes[0].set_ylabel("mean relative error, ordinary values (%)")
    axes[0].set_title("With a 100x outlier present")
    axes[0].legend(frameon=False, fontsize=9)

    mults = np.array([1, 3, 10, 30, 100, 300, 1000], dtype=float)
    for fmt, block, colour, style, label in (
        ("int8", n, RED, "-", "int8, per-tensor"),
        ("int8", 128, ORANGE, "-", "int8, block 128"),
        ("fp8", n, VIOLET, "--", "fp8, per-tensor"),
        ("fp8", 128, BLUE, "-", "fp8, block 128"),
    ):
        axes[1].plot(mults, [error(fmt, block, m) for m in mults], style, marker="o", ms=4, color=colour, label=label)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("outlier magnitude (x the typical value)")
    axes[1].set_ylabel("mean relative error, ordinary values (%)")
    axes[1].set_title("fp8 spends exponent bits so scaling does not have to")
    axes[1].legend(frameon=False, fontsize=8.5)

    _finish(
        fig,
        "fp8-scaling-granularity.svg",
        "4096 standard-normal values with four outliers, quantised two ways. int8 has a fixed step set by the block maximum, so one\n"
        "outlier consumes the range every other value needed: per-tensor error runs away with outlier size, and shrinking the block is\n"
        "the only fix. fp8 carries its own exponent per element, so it barely notices -- which is the real reason a low-bit integer\n"
        "format lives or dies on scaling granularity while fp8 does not. Fine-grained fp8 scaling (DeepSeek-V3's 128-wide blocks,\n"
        "Blackwell's 32-element MX) still buys the last fraction of a percent, but fp8's harder problem is accumulation precision, not\n"
        "this.",
    )


# --------------------------------------------------------------------------
# 18. Muon: what orthogonalizing an update actually does
# --------------------------------------------------------------------------


def fig_muon() -> None:
    """A momentum update is dominated by a few directions; Muon equalizes them."""
    rng = np.random.default_rng(3)
    m, n = 256, 128
    # A realistic momentum buffer: low-rank-dominated, with a long tail.
    scales = np.concatenate([np.linspace(9.0, 3.0, 6), 1.0 / np.sqrt(np.arange(1, n - 5))])
    G = (rng.normal(size=(m, n)) * scales) @ np.linalg.qr(rng.normal(size=(n, n)))[0]

    def newton_schulz(X: np.ndarray, steps: int = 5) -> np.ndarray:
        a, b, c = 3.4445, -4.7750, 2.0315
        Y = X / (np.linalg.norm(X) + 1e-7)
        transposed = Y.shape[0] > Y.shape[1]
        if transposed:
            Y = Y.T
        for _ in range(steps):
            A = Y @ Y.T
            Y = a * Y + (b * A + c * (A @ A)) @ Y
        return Y.T if transposed else Y

    s_raw = np.linalg.svd(G, compute_uv=False)
    s_ns = np.linalg.svd(newton_schulz(G), compute_uv=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    axes[0].plot(s_raw / s_raw[0], "o-", ms=3.5, color=RED, label="raw momentum update")
    axes[0].plot(s_ns / s_ns[0], "o-", ms=3.5, color=VIOLET, label="after 5 Newton-Schulz steps")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("singular value index")
    axes[0].set_ylabel("singular value (normalized)")
    axes[0].set_title("Muon flattens the update's spectrum")
    axes[0].legend(frameon=False, fontsize=9)

    frac_raw = np.cumsum(s_raw**2) / np.sum(s_raw**2)
    frac_ns = np.cumsum(s_ns**2) / np.sum(s_ns**2)
    axes[1].plot(np.arange(1, n + 1), frac_raw * 100, color=RED, lw=2, label="raw momentum update")
    axes[1].plot(np.arange(1, n + 1), frac_ns * 100, color=VIOLET, lw=2, label="orthogonalized")
    k = int(np.searchsorted(frac_raw, 0.5) + 1)
    axes[1].axvline(k, color=MUTED, ls="--", lw=1)
    axes[1].text(k + 6, 20, f"half the raw update's\nenergy sits in {k} of {n} directions", fontsize=8.5, color=MUTED)
    axes[1].set_xlabel("number of directions kept")
    axes[1].set_ylabel("cumulative share of update energy (%)")
    axes[1].set_title("...so the step stops being a few directions")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")

    _finish(
        fig,
        "muon-orthogonalization.svg",
        "A synthetic 256x128 momentum buffer built to be low-rank-dominated, the way real ones are, and the same matrix after Muon's\n"
        "five quintic Newton-Schulz steps (coefficients 3.4445, -4.7750, 2.0315). Newton-Schulz approximates the orthogonal factor of\n"
        "the update, driving every singular value toward 1, so a step moves the weight matrix by a comparable amount in every direction\n"
        "instead of being spent on the few the gradient happens to be largest in. It applies to 2-D hidden matrices only.",
    )


# --------------------------------------------------------------------------
# 19. Prefill/decode disaggregation
# --------------------------------------------------------------------------


def fig_pd_disaggregation() -> None:
    """Colocating prefill and decode makes every decode step wait behind a
    prompt; separate pools do not."""
    d = Diagram(68, caption_lines=5)

    PREFILL, DECODE, SPAN_MS = 120.0, 12.0, 336.0
    T0, T1 = 16.0, 98.0

    def t(ms: float) -> float:
        return T0 + (ms / SPAN_MS) * (T1 - T0)

    # A steady 12 ms cadence, interrupted at 120 ms by one arriving prompt.
    before = [x * DECODE for x in range(10)]           # tokens land at 12 … 120
    after = [240.0 + x * DECODE for x in range(8)]     # cadence resumes at 240

    d.note(0, 64, "Colocated — one arriving prompt stalls every user "
                  "mid-generation", color=INK, scale=PT_LABEL)
    d.lane(54, "GPU 0")
    for s in before + after:
        d.span(t(s), t(s + DECODE), 54, kind="alt")
    d.span(t(120), t(120 + PREFILL), 54, kind="warn")

    # The gap a decoding user actually experiences: the last token lands at
    # 120 ms and the next at 252, because the prompt runs to completion first.
    for ms in (120.0, 252.0):
        d.ax.plot([t(ms), t(ms)], [50.6, 47.0], color=SOFT, linewidth=0.8,
                  linestyle=(0, (2, 2)), zorder=1)
    d.ax.annotate(
        "", xy=(t(120), 47.8), xytext=(t(252), 47.8),
        arrowprops=dict(arrowstyle="<->", color=MUTED, linewidth=0.8),
    )
    d.note((t(120) + t(252)) / 2, 44.5,
           "132 ms between tokens, against 12 ms when idle",
           ha="center", color=MUTED, italic=True)

    d.note(0, 38, "Disaggregated — prefill runs on its own pool, decode keeps "
                  "its cadence", color=INK, scale=PT_LABEL)
    d.lane(29, "prefill pool")
    d.span(t(120), t(120 + PREFILL), 29, kind="warn")
    d.lane(19, "decode pool")
    for x in range(28):
        d.span(t(x * DECODE), t((x + 1) * DECODE), 19, kind="alt")

    d.scale(T0, T1, 12, [(t(ms), f"{ms:.0f}") for ms in (0, 100, 200, 300)],
            label="time (ms)")

    d.span(18, 21, 2.5, h=3.2, kind="warn")
    d.note(22.5, 2.5, "prefill (compute-bound)")
    d.span(52, 55, 2.5, h=3.2, kind="alt")
    d.note(56.5, 2.5, "decode step (memory-bound)")

    d.finish(
        "prefill-decode-disaggregation.svg",
        "Prefill and decode want opposite things from a GPU: prefill saturates the tensor cores on one long\n"
        "prompt, decode is bandwidth-bound and has to come round every few milliseconds or generation visibly\n"
        "stutters. Sharing a pool means each arriving prompt blocks every in-flight generation for its whole\n"
        "duration, so it is inter-token latency that degrades, not throughput. Splitting the pools and shipping\n"
        "the KV cache across the interconnect lets each half be scheduled and scaled for its own bottleneck.",
    )



# --------------------------------------------------------------------------
# 20. GRPO's advantage normalization
# --------------------------------------------------------------------------


def fig_grpo_advantage() -> None:
    """Dividing by the group std hands the biggest gradients to the least useful prompts."""
    group = 8
    successes = np.arange(1, group)  # 0 and 8 give a zero-variance group and no signal at all
    p = successes / group
    std = np.sqrt(p * (1 - p))

    adv_norm = (1 - p) / std        # advantage on a correct response, std-normalized
    adv_plain = 1 - p               # advantage on a correct response, mean-only (Dr. GRPO)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    axes[0].plot(successes, adv_norm, "o-", color=RED, label=r"GRPO: $(r - \mu)/\sigma$")
    axes[0].plot(successes, adv_plain, "o-", color=GREEN, label=r"mean-only: $r - \mu$")
    axes[0].set_xlabel(f"correct responses out of {group}")
    axes[0].set_ylabel("advantage on a correct response")
    axes[0].set_title("Std division inflates near-solved and near-hopeless prompts")
    axes[0].legend(frameon=False, fontsize=9)

    weight = adv_norm / adv_plain  # = 1/std
    axes[1].bar(successes, weight, color=[GREEN if 2 <= s <= 6 else RED for s in successes], width=0.62)
    axes[1].set_xlabel(f"correct responses out of {group}")
    axes[1].set_ylabel("gradient weight relative to mean-only")
    axes[1].set_title(f"The 1/8 and 7/8 prompts pull {weight.max():.1f}x harder")
    axes[1].grid(axis="x", visible=False)
    for s, w in zip(successes, weight):
        axes[1].text(s, w * 1.02, f"{w:.2f}x", ha="center", fontsize=8.5, color=MUTED)
    axes[1].set_ylim(top=weight.max() * 1.18)

    _finish(
        fig,
        "grpo-advantage.svg",
        "Binary rewards, group of 8. GRPO divides the group-centred reward by the group standard deviation, and for a Bernoulli group\n"
        "that standard deviation is smallest exactly where the prompt is nearly always solved or nearly never solved -- the prompts\n"
        "with the least left to teach. The division therefore scales their gradients up by 1/sigma while a prompt at the 50% frontier,\n"
        "the informative one, gets the smallest weight. Dr. GRPO's fix is to drop the division and centre only. A group that is all\n"
        "right or all wrong has zero variance and contributes nothing either way.",
    )


# --------------------------------------------------------------------------
# 21. MoE anatomy: total vs active, and what routing collapse costs
# --------------------------------------------------------------------------


def fig_moe() -> None:
    models = [
        ("Mixtral 8x7B", 46.7, 12.9),
        ("GPT-OSS-120B", 117.0, 5.1),
        ("Qwen3-235B-A22B", 235.0, 22.0),
        ("DeepSeek-V3", 671.0, 37.0),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    names = [m[0] for m in models]
    total = np.array([m[1] for m in models])
    active = np.array([m[2] for m in models])
    y = np.arange(len(models))
    axes[0].barh(y, total, height=0.6, color=GRID, edgecolor=MUTED, linewidth=0.8, label="total parameters (memory)")
    axes[0].barh(y, active, height=0.6, color=VIOLET, label="active per token (compute)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("billions of parameters")
    axes[0].set_title("You store the whole model and pay for a slice")
    axes[0].legend(frameon=False, fontsize=9, loc="center right")
    axes[0].grid(axis="y", visible=False)
    for yi, (t, a) in enumerate(zip(total, active)):
        axes[0].text(t + 12, yi, f"{t / a:.0f}x sparsity", va="center", fontsize=8.5, color=MUTED)
    axes[0].set_xlim(right=total.max() * 1.32)

    n_exp, top_k, tokens = 64, 8, 40000
    rng = np.random.default_rng(11)
    balanced = rng.multinomial(tokens * top_k, np.full(n_exp, 1 / n_exp)) / (tokens * top_k / n_exp)
    skew = np.exp(-np.arange(n_exp) / 9.0)
    collapsed = rng.multinomial(tokens * top_k, skew / skew.sum()) / (tokens * top_k / n_exp)

    order_c = np.sort(collapsed)[::-1]
    order_b = np.sort(balanced)[::-1]
    axes[1].plot(order_b, color=GREEN, lw=2, label="balanced routing")
    axes[1].plot(order_c, color=RED, lw=2, label="collapsed routing")
    axes[1].axhline(1.0, color=MUTED, ls="--", lw=1)
    axes[1].text(n_exp * 0.62, 1.12, "perfectly even load", fontsize=8.5, color=MUTED)
    axes[1].set_xlabel("experts, sorted by load")
    axes[1].set_ylabel("tokens routed / even share")
    axes[1].set_title(f"A step costs what the busiest expert costs (top-{top_k} of {n_exp})")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].annotate(
        f"slowest expert does {order_c[0]:.1f}x its share:\nevery other GPU waits for it",
        xy=(0, order_c[0]),
        xytext=(n_exp * 0.30, order_c[0] * 0.80),
        fontsize=8.5,
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1),
    )

    _finish(
        fig,
        "moe-anatomy.svg",
        "Left: published total and active parameter counts. Sparsity is the whole point -- DeepSeek-V3 holds 671B parameters but spends\n"
        "37B of arithmetic per token -- and it is also the whole problem, because memory and interconnect are sized by the number you\n"
        "are not computing with. Right: simulated expert load over 40k tokens for balanced routing versus a collapsed router. Under\n"
        "expert parallelism each expert lives on its own device, so a step finishes when the busiest one does; this is what the\n"
        "auxiliary balance loss, and DeepSeek-V3's aux-loss-free bias adjustment, exist to prevent.",
    )


# --------------------------------------------------------------------------
# 22. Test-time compute
# --------------------------------------------------------------------------


def fig_test_time_compute() -> None:
    """Two ways to spend more compute at inference, and where each one stops paying."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    k = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
    for p, colour, label in ((0.30, BLUE, "per-sample accuracy 30%"), (0.55, VIOLET, "55%"), (0.75, GREEN, "75%")):
        axes[0].plot(k, (1 - (1 - p) ** k) * 100, "o-", color=colour, label=f"pass@k, {label}")
        # Majority voting cannot exceed the chance the modal answer is right.
        axes[0].plot(k, np.full_like(k, p / (p + (1 - p) / 3) * 100, dtype=float), ls="--", lw=1.2, color=colour)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("samples drawn (k)")
    axes[0].set_ylabel("accuracy (%)")
    axes[0].set_title("Sampling: pass@k soars, votable accuracy plateaus")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].text(1.15, 92, "dashed: majority-vote ceiling", fontsize=8.5, color=MUTED)

    tokens = np.logspace(np.log10(256), np.log10(65536), 40)
    for ceiling, colour, label in ((0.92, GREEN, "problem within reach"), (0.55, AMBER, "problem at the edge"), (0.12, RED, "problem out of reach")):
        acc = ceiling * (1 - np.exp(-np.log(tokens / 200) / 1.6)).clip(0, 1)
        axes[1].plot(tokens, acc * 100, color=colour, lw=2, label=label)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("reasoning tokens spent per problem")
    axes[1].set_ylabel("accuracy (%)")
    axes[1].set_title("Thinking longer: log-linear, then flat")
    axes[1].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "test-time-compute.svg",
        "Both panels are closed-form models, not measured results -- they show the shapes to reason with, not numbers to quote. Left:\n"
        "pass@k assumes independent samples, so it rises fast, but you only get to keep it if a verifier can tell you which sample was\n"
        "right. With majority voting instead of a verifier you are capped by how often the modal answer is correct, which is why\n"
        "verifiable domains behave so differently from open-ended ones. Right: accuracy against thinking tokens is roughly linear in\n"
        "log compute until it saturates at whatever that problem's ceiling is -- more thinking never rescues a problem the model\n"
        "cannot do, and wastes tokens on ones it already could.",
    )


# --------------------------------------------------------------------------
# 23. Sparse attention: what "linear-ish" attention actually buys
# --------------------------------------------------------------------------


def fig_sparse_attention() -> None:
    """Block-sparse selection keeps the quadratic term from dominating."""
    n, block = 64, 8
    idx = np.arange(n)
    causal = (idx[:, None] >= idx[None, :]).astype(float)

    rng = np.random.default_rng(5)
    n_blocks = n // block
    selected = np.zeros((n, n))
    for qb in range(n_blocks):
        allowed = np.arange(qb + 1)
        keep = allowed if allowed.size <= 3 else np.concatenate([[0], rng.choice(allowed[1:-1], 1), [qb]])
        for kb in keep:
            selected[qb * block : (qb + 1) * block, kb * block : (kb + 1) * block] = 1.0
    selected *= causal

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1, 1, 1.7]})

    for ax, (mat, title) in zip(
        axes,
        ((causal, "Dense causal\nevery query sees every past key"), (selected, "Block-sparse selection\ntop blocks + the local block")),
    ):
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1.35, interpolation="nearest", aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("key position", fontsize=9)
        ax.set_xticks([0, n - 1])
        ax.set_yticks([0, n - 1])
        ax.grid(False)
    axes[0].set_ylabel("query position", fontsize=9)

    ax = axes[2]
    d_model, layers = 4096, 32
    contexts = np.logspace(np.log10(1024), np.log10(1_048_576), 40)
    dense_share = contexts / (12 * d_model)
    # Selection keeps a fixed budget of blocks per query, so the attention term
    # stops growing with context and the model reverts to its linear 6ND cost.
    budget = 8192.0
    sparse_share = np.minimum(contexts, budget) / (12 * d_model)
    ax.plot(contexts, dense_share * 100, color=RED, lw=2, label="dense causal attention")
    ax.plot(contexts, sparse_share * 100, color=GREEN, lw=2, label=f"selection, {int(budget)}-token budget")
    ax.axhline(50, color=MUTED, ls="--", lw=1.2)
    ax.text(1300, 54, "attention is half the model's FLOPs", fontsize=8.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("attention FLOPs as % of the 6ND term")
    ax.set_title("Where attention stops being a rounding error", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    _finish(
        fig,
        "sparse-attention.svg",
        "Left two: dense causal attention against a block-sparse pattern that keeps a small budget of key blocks per query, always\n"
        "including the local one. Right: for a 32-layer model at d_model 4096, the attention term is S/(12d) of the 6ND estimate -- 8%\n"
        "at 4k, half the 6ND term at 6d = 24.6k tokens, and dominant beyond -- which is why long context, not parameter count, is what\n"
        "forces the issue. Capping each query's key budget flattens that curve: the same argument behind NSA and MoBA, and the reason a\n"
        "trained-in sparse pattern beats bolting sparsity onto a dense checkpoint at inference time.",
    )


# --------------------------------------------------------------------------
# 24. Why long-horizon agents fail: reliability compounds
# --------------------------------------------------------------------------


def fig_agent_horizon() -> None:
    """A 99%-reliable step is a coin flip by step 70."""
    steps = np.arange(1, 201)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    for rel, colour in ((0.90, RED), (0.95, ORANGE), (0.99, BLUE), (0.999, GREEN)):
        axes[0].plot(steps, rel**steps * 100, color=colour, lw=2, label=f"{rel:.1%} per step")
    axes[0].axhline(50, color=MUTED, ls="--", lw=1.2)
    axes[0].text(112, 54, "coin flip", fontsize=8.5, color=MUTED)
    axes[0].set_xlabel("steps in the task")
    axes[0].set_ylabel("end-to-end success (%)")
    axes[0].set_title("Independent steps multiply")
    axes[0].legend(frameon=False, fontsize=9)

    horizons = np.array([5, 10, 25, 50, 100, 250, 500, 1000])
    for target, colour in ((0.5, BLUE), (0.9, VIOLET), (0.99, RED)):
        required = target ** (1 / horizons)
        axes[1].plot(horizons, (1 - required) * 100, "o-", color=colour, lw=2, label=f"{target:.0%} end-to-end")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("task horizon (steps)")
    axes[1].set_ylabel("per-step error budget (%)")
    axes[1].set_title("What a longer task demands of each step")
    axes[1].legend(frameon=False, fontsize=9)

    _finish(
        fig,
        "agent-horizon.svg",
        "The arithmetic that makes long-horizon agents hard, assuming steps fail independently. A 99%-reliable step -- which sounds\n"
        "excellent -- is a coin flip by step 70 and near-hopeless by step 200. Right: to finish a 100-step task nine times out of ten,\n"
        "every step needs an error budget near 0.1%. This is why the useful work is recovery rather than accuracy: checkpointing,\n"
        "verification, and retry break the chain into segments so a single bad step costs one segment instead of the run. Real steps\n"
        "are not independent -- errors correlate, and a model that recovers turns some failures into successes -- so treat these as\n"
        "the pessimistic bound that motivates the engineering, not a prediction.",
    )


# --------------------------------------------------------------------------
# Block-diagram toolkit
#
# The plots in this file answer "how does this quantity behave?". A block
# diagram answers "what flows where?", which is the question most of these
# modules actually raise, and it is the picture the ML literature reaches for.
#
# The look is deliberately plain: white boxes, one stroke weight, one corner
# radius, a single accent used only where the figure's point lives. Colour
# carries meaning here or it is not used, because a diagram where every box is
# a different colour is a diagram where colour says nothing.
#
# Geometry is on a grid 100 units wide, with y in the same units. Every offset
# below is absolute rather than a fraction of the box it sits in: proportional
# padding is what makes a set of differently-sized boxes look subtly wrong.
# --------------------------------------------------------------------------

from matplotlib.path import Path as _MplPath

_RAW_FIGURE = plt.figure  # bound before the textbook renderer patches pyplot

# The textbook renderer sets this False: there, LaTeX draws the caption, so the
# diagram fills its canvas instead of reserving a band for one.
DRAW_CAPTIONS = True

# Fonts are a fraction of canvas width rather than fixed points. A figure drawn
# W inches wide and scaled into the book's 4.9in column lands at (pt * 4.9 / W),
# so tying pt to W is what makes one diagram legible on the course page and on
# a book page without redrawing it.
DIAGRAM_W_IN = 7.2

PAPER = "#ffffff"
RULE = "#334155"  # every box edge and arrow, unless the box is accented
SOFT = "#94a3b8"  # group enclosures, span markers, margin notes
WASH = "#f1f5f9"  # inert fills

# At most three accents in one figure, and only where they mean something.
KINDS = {
    "op": (PAPER, RULE, INK),
    "key": ("#f2eff8", "#4a2b7a", INK),  # the book's accent family
    "alt": ("#ecf5f4", "#0f766e", INK),
    "warn": ("#fdf4e7", "#b45309", INK),
    "inert": (WASH, SOFT, MUTED),
    "ghost": ("none", SOFT, SOFT),
}

# One radius, one stroke, one label rhythm — shared by every diagram.
RADIUS = 1.15
STROKE = 0.9
LABEL_RISE = 1.5  # label lifts this far when a sub-label sits under it
SUB_DROP = 2.6

# Content is laid out in 0..100; the canvas extends a little past that on all
# sides so a group enclosure or an edge label at the boundary has room to sit
# without being clipped.
MARGIN = 3.5

PT_LABEL = 1.00
PT_SUB = 0.84
PT_EDGE = 0.80
PT_NOTE = 0.80


class Node:
    """A placed box. Exposes the anchor points arrows connect to."""

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def center(self):
        return (self.x, self.y)

    @property
    def left(self):
        return (self.x - self.w / 2, self.y)

    @property
    def right(self):
        return (self.x + self.w / 2, self.y)

    @property
    def top(self):
        return (self.x, self.y + self.h / 2)

    @property
    def bottom(self):
        return (self.x, self.y - self.h / 2)

    def _toward(self, other: "Node"):
        """The edge of self that faces `other`, by dominant direction."""
        dx, dy = other.x - self.x, other.y - self.y
        if abs(dx) / max(self.w, 1e-6) >= abs(dy) / max(self.h, 1e-6):
            return self.right if dx >= 0 else self.left
        return self.top if dy >= 0 else self.bottom


class Diagram:
    """A block-diagram canvas 100 units wide and `height` units tall."""

    def __init__(self, height: float, *, width_in: float = DIAGRAM_W_IN,
                 caption_lines: int = 3) -> None:
        self.height = height
        self.pt = 1.78 * width_in
        drawn_in = width_in * (height + 2 * MARGIN) / (100.0 + 2 * MARGIN)
        # An absolute band: the caption is a fixed number of lines of 9.5pt
        # type, so reserving a *fraction* would scale it with the drawing.
        band_in = (0.20 + 0.14 * caption_lines) if DRAW_CAPTIONS else 0.0
        fig_h = drawn_in + band_in
        fig = _RAW_FIGURE(figsize=(width_in, fig_h))
        ax = fig.add_axes((0, band_in / fig_h, 1, drawn_in / fig_h))
        ax._diagram = True
        ax.set_xlim(-MARGIN, 100 + MARGIN)
        ax.set_ylim(-MARGIN, height + MARGIN)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(BG)
        self.fig, self.ax = fig, ax
        self._fits: list = []  # (text artist, node) pairs checked by finish()

    # -- primitives --------------------------------------------------------

    def box(self, x: float, y: float, label: str, *, w: float = 30.0,
            h: float = 11.0, kind: str = "op", sub: str | None = None,
            z: int = 2) -> Node:
        """A labelled box centred on (x, y). `sub` is a second, smaller line
        under the label: a shape, a count, a cost."""
        fill, edge, ink = KINDS[kind]
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (x - w / 2 + RADIUS, y - h / 2 + RADIUS),
                w - 2 * RADIUS, h - 2 * RADIUS,
                boxstyle=f"round,pad={RADIUS},rounding_size={RADIUS}",
                linewidth=STROKE, facecolor=fill, edgecolor=edge,
                linestyle=(0, (4, 2.5)) if kind == "ghost" else "-",
                zorder=z,
            )
        )
        # A two-line sub-label needs the pair pushed further apart than a
        # one-line one, or the label and the sub close up and touch.
        extra = 1.3 * (sub.count(chr(10)) if sub else 0)
        self._fits.append((self.ax.text(
            x, y + (LABEL_RISE + extra if sub else 0.0), label,
            ha="center", va="center", color=ink, zorder=z + 1,
            fontsize=self.pt * PT_LABEL, linespacing=1.3,
        ), Node(x, y, w, h)))
        if sub is not None:
            self._fits.append((self.ax.text(
                x, y - SUB_DROP - extra, sub, ha="center", va="center",
                color=SOFT if kind == "ghost" else MUTED, zorder=z + 1,
                fontsize=self.pt * PT_SUB, linespacing=1.25,
            ), Node(x, y, w, h)))
        return Node(x, y, w, h)

    def column(self, x: float, top: float, items, *, gap: float = 6.0,
               w: float = 32.0, h: float = 11.0, arrows: bool = True,
               labels=None) -> list:
        """A vertical chain of boxes with one uniform gap, wired top to bottom.

        `items` is a list of (label, sub, kind) triples — sub and kind may be
        omitted. Even spacing is guaranteed by construction rather than by the
        caller getting every coordinate right."""
        nodes, y = [], top - h / 2
        for item in items:
            label, sub, kind = (tuple(item) + (None, "op"))[:3] if isinstance(
                item, (tuple, list)) else (item, None, "op")
            nodes.append(self.box(x, y, label, sub=sub, kind=kind, w=w, h=h))
            y -= h + gap
        if arrows:
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                self.arrow(a, b, label=labels[i] if labels else None)
        return nodes

    def row(self, y: float, left: float, items, *, gap: float = 6.0,
            w: float = 22.0, h: float = 13.0, arrows: bool = True,
            labels=None) -> list:
        """A horizontal chain of boxes with one uniform gap, wired left to
        right. Same contract as `column`."""
        nodes, x = [], left + w / 2
        for item in items:
            label, sub, kind = (tuple(item) + (None, "op"))[:3] if isinstance(
                item, (tuple, list)) else (item, None, "op")
            nodes.append(self.box(x, y, label, sub=sub, kind=kind, w=w, h=h))
            x += w + gap
        if arrows:
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                self.arrow(a, b, label=labels[i] if labels else None)
        return nodes

    def arrow(self, src, dst, *, label: str | None = None,
              color: str | None = None, dashed: bool = False,
              curve: float = 0.0, shift: tuple = (0.0, 0.0),
              width: float = 1.0, z: int = 4) -> None:
        """Connect two Nodes. Each hands off from whichever edge faces the
        other, so callers state intent rather than geometry."""
        a = src._toward(dst) if isinstance(src, Node) else src
        b = dst._toward(src) if isinstance(dst, Node) else dst
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=self.pt * 0.8,
                # `width` scales the stroke so an edge can carry a magnitude —
                # an attention weight, a share of traffic — in its thickness.
                linewidth=STROKE * width, color=color or RULE, zorder=z,
                shrinkA=0.0, shrinkB=0.0,
                linestyle=(0, (4, 2.5)) if dashed else "-",
                connectionstyle=f"arc3,rad={curve}",
            )
        )
        if label:
            mx, my = (a[0] + b[0]) / 2 + shift[0], (a[1] + b[1]) / 2 + shift[1]
            self.ax.text(
                mx, my, label, ha="center", va="center", color=MUTED,
                fontsize=self.pt * PT_EDGE, zorder=z + 1, linespacing=1.25,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def elbow(self, src: Node, dst: Node, *, x: float | None = None,
              y: float | None = None, label: str | None = None,
              color: str | None = None, dashed: bool = False, z: int = 4) -> None:
        """A right-angled connector. `x` routes out sideways to that column and
        back in; `y` routes out vertically to that row and across. Use it to
        take a long link around the outside instead of diagonally through the
        middle of the figure."""
        if x is not None:
            a = src.right if x > src.x else src.left
            b = dst.right if x > dst.x else dst.left
            verts = [a, (x, a[1]), (x, b[1]), b]
        else:
            a = src.top if y > src.y else src.bottom
            b = dst.top if y > dst.y else dst.bottom
            verts = [a, (a[0], y), (b[0], y), b]
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                path=_MplPath(verts, [_MplPath.MOVETO] + [_MplPath.LINETO] * 3),
                arrowstyle="-|>", mutation_scale=self.pt * 0.8,
                linewidth=STROKE, color=color or RULE, zorder=z,
                linestyle=(0, (4, 2.5)) if dashed else "-",
            )
        )
        if label:
            self.ax.text(
                verts[1][0], (verts[1][1] + verts[2][1]) / 2, label,
                ha="center", va="center", color=MUTED, rotation=90,
                fontsize=self.pt * PT_EDGE, zorder=z + 1,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def group(self, nodes, label: str | None = None, *, pad: float = 3.5,
              above: bool = True) -> None:
        """A dashed enclosure around a set of boxes: a stage, a device, a
        repeated block."""
        x0 = min(n.x - n.w / 2 for n in nodes) - pad
        x1 = max(n.x + n.w / 2 for n in nodes) + pad
        y0 = min(n.y - n.h / 2 for n in nodes) - pad
        y1 = max(n.y + n.h / 2 for n in nodes) + pad
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0 + RADIUS, y0 + RADIUS), x1 - x0 - 2 * RADIUS,
                y1 - y0 - 2 * RADIUS,
                boxstyle=f"round,pad={RADIUS},rounding_size={RADIUS}",
                linewidth=0.8, facecolor="none", edgecolor=SOFT,
                linestyle=(0, (5, 3)), zorder=0,
            )
        )
        if label:
            self.ax.text(
                x0, y1 + 1.6 if above else y0 - 1.6, label,
                ha="left", va="bottom" if above else "top",
                color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1,
            )

    def note(self, x: float, y: float, s: str, *, ha: str = "left",
             va: str = "center", color: str = MUTED, italic: bool = False,
             scale: float = PT_NOTE, z: int = 5) -> None:
        """A margin note. Keep these short and out of the flow — the boxes and
        the edge labels should carry the figure on their own."""
        self.ax.text(
            x, y, s, ha=ha, va=va, color=color, fontsize=self.pt * scale,
            zorder=z, linespacing=1.35, style="italic" if italic else "normal",
        )

    def title(self, s: str) -> None:
        """A short line across the top. Optional — the LaTeX caption carries
        the explanation, so a title should name the figure, not argue."""
        self.ax.text(
            50, self.height - 1.5, s, ha="center", va="top", color=INK,
            fontsize=self.pt * PT_LABEL, zorder=5,
        )

    def brace(self, x0: float, x1: float, y: float, label: str, *,
              below: bool = True) -> None:
        """A span marker under (or over) a run of boxes."""
        tick = 1.4 if below else -1.4
        self.ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick],
                     color=SOFT, linewidth=0.8, zorder=1, clip_on=False)
        self.ax.text((x0 + x1) / 2, y + (-2.4 if below else 1.6), label,
                     ha="center", va="top" if below else "bottom",
                     color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1)

    def span(self, x0: float, x1: float, y: float, *, h: float = 5.0,
             kind: str = "op", label: str | None = None, z: int = 2) -> Node:
        """A bar from x0 to x1 centred on y — one interval on a timeline.

        Square corners rather than the rounded box corner: a schedule reads as
        a set of abutting intervals, and rounding makes neighbours look like
        they have gaps between them when they do not."""
        fill, edge, ink = KINDS[kind]
        self.ax.add_patch(
            mpatches.Rectangle(
                (x0, y - h / 2), x1 - x0, h, linewidth=STROKE * 0.8,
                facecolor=fill, edgecolor=edge, zorder=z,
            )
        )
        node = Node((x0 + x1) / 2, y, x1 - x0, h)
        if label:
            self._fits.append((self.ax.text(
                node.x, y, label, ha="center", va="center", color=ink,
                zorder=z + 1, fontsize=self.pt * PT_SUB,
            ), node))
        return node

    def scale(self, x0: float, x1: float, y: float, ticks, *,
              label: str | None = None) -> None:
        """A horizontal axis line with labelled ticks, for timelines.

        `ticks` is a sequence of (x, text) pairs already in canvas units."""
        self.ax.plot([x0, x1], [y, y], color=SOFT, linewidth=0.8, zorder=1)
        for tx, text in ticks:
            self.ax.plot([tx, tx], [y, y - 1.2], color=SOFT, linewidth=0.8,
                         zorder=1)
            self.ax.text(tx, y - 2.0, text, ha="center", va="top", color=MUTED,
                         fontsize=self.pt * PT_EDGE, zorder=1)
        if label:
            self.ax.text((x0 + x1) / 2, y - 5.6, label, ha="center", va="top",
                         color=MUTED, fontsize=self.pt * PT_NOTE, zorder=1)

    def lane(self, y: float, name: str, *, x: float = 14.0) -> None:
        """The row label sitting to the left of a timeline lane."""
        self.ax.text(x, y, name, ha="right", va="center", color=INK,
                     fontsize=self.pt * PT_SUB, zorder=3)

    def overflows(self) -> list:
        """Every in-box label that does not actually fit inside its box.

        Eyeballing a preview does not reliably catch a label overhanging its
        border by a millimetre, and that is the defect readers notice first, so
        the check is mechanical: measure each label against the box it was
        placed in and report anything that does not clear its border with a margin.
        """
        self.fig.canvas.draw()
        inv = self.ax.transData.inverted()
        bad = []
        for art, node in self._fits:
            bb = art.get_window_extent(
                self.fig.canvas.get_renderer()).transformed(inv)
            if bb.width > node.w - 2.5 or bb.height > node.h - 1.5:
                bad.append((art.get_text().replace(chr(10), " / "),
                            bb.width, bb.height, node.w, node.h))
        return bad

    def finish(self, name: str, caption: str) -> None:
        for text, tw, th, bw, bh in self.overflows():
            print(f"  ! {name}: {text!r} needs {tw:.0f}x{th:.0f} "
                  f"but the box is {bw:.0f}x{bh:.0f}")
        _finish(self.fig, name, caption)


def fig_attention_dataflow() -> None:
    """Multi-head attention as the code actually runs it, shape by shape."""
    d = Diagram(130, caption_lines=5)

    x = d.box(50, 123, "hidden states $X$", sub="(B, S, d)", w=38, h=12)

    q = d.box(17, 104, r"$X\,W_Q$", sub="queries", w=24, h=12, kind="key")
    k = d.box(46, 104, r"$X\,W_K$", sub="keys", w=24, h=12, kind="key")
    v = d.box(75, 104, r"$X\,W_V$", sub="values", w=24, h=12, kind="key")
    d.group([q, k, v], r"one $(d,\,3d)$ matmul in practice", above=True)

    for node in (q, k, v):
        d.arrow(x, node)

    scores, _scaled, _masked, weights = d.column(
        31, 92,
        [
            (r"$Q\,K^{\top}$", "(B, H, S, S)", "op"),
            (r"divide by $\sqrt{d_h}$", "holds the logits at $O(1)$", "op"),
            ("add the causal mask", r"$-\infty$ above the diagonal", "warn"),
            ("softmax over keys", "each row sums to 1", "op"),
        ],
        gap=4.0, w=34, h=12,
    )
    d.arrow(q, scores, label=r"(B, H, S, $d_h$)", shift=(-8.0, 1.5))
    d.arrow(k, scores)

    d.note(53, 86, "the head split is a reshape\nand a transpose, not a loop",
           color=SOFT, italic=True)
    d.note(53, 54, r"$-\infty$ becomes exactly 0" "\nonce the softmax runs",
           color=SOFT, italic=True)

    av = d.box(38, 22, r"weights $\times\ V$", sub="(B, H, S, $d_h$)", w=34, h=12)
    d.arrow(weights, av, label="(B, H, S, S)", shift=(-9.0, 0))
    d.elbow(v, av, x=92)

    out = d.box(38, 6, r"merge heads, then $W_O$", sub="(B, S, d)", w=44, h=11,
                kind="key")
    d.arrow(av, out)

    d.finish(
        "attention-dataflow.svg",
        "One attention layer as the tensors actually move through it, with the shape carried on\n"
        "every edge. Three things here are what implementations get wrong: the head split is a\n"
        "reshape and a transpose rather than a loop over heads, the mask is added to the logits\n"
        "before the softmax rather than applied to probabilities after it, and the closing merge\n"
        "is the exact inverse of the split.",
    )


def fig_posttraining_map() -> None:
    """The post-training pipeline, read as a story of removal."""
    d = Diagram(58, caption_lines=3)

    base, sft, rm, ppo = d.row(
        42, 0,
        [
            ("pretrained\nbase model", None, "inert"),
            ("SFT", "instruction\npairs", "op"),
            ("reward model", "pairwise\npreferences", "op"),
            ("PPO", "actor, critic, RM,\nKL to reference", "op"),
        ],
        gap=4.0, w=22, h=17,
    )
    d.group([base, sft, rm, ppo], "the classic RLHF pipeline — capability, and cost, "
                                  "increase to the right", pad=3.0)

    dpo = d.box(56, 12, "DPO", sub="no reward model,\nno sampling loop",
                w=26, h=17, kind="key")
    grpo = d.box(87, 12, "GRPO", sub="no critic — a group\nmean stands in",
                 w=26, h=17, kind="key")

    d.arrow(sft, dpo, dashed=True)
    d.arrow(rm, grpo, dashed=True)

    d.note(0, 12, "each method below\ndeletes a component\nof the row above",
           italic=True)

    d.finish(
        "posttraining-map.svg",
        "The classic RLHF pipeline is the top row. DPO reparameterizes its objective so the policy can be\n"
        "trained directly on preference pairs, deleting both the reward model and the sampling loop. GRPO\n"
        "keeps online RL but replaces the learned value network with the mean reward of a sampled group.",
    )



def fig_backprop_linear() -> None:
    """The backward pass through one linear layer: upstream times local,
    with the batch dimension kept or summed by the sharing rule."""
    d = Diagram(62, caption_lines=4)

    xin = d.box(10, 52, "$X$", sub="$(m,\\ n_{in})$", w=14, h=12, kind="inert")
    lin = d.box(37, 52, "$Z = XW + b$", sub="weights $W$, bias $b$", w=28, h=12)
    rest = d.box(72, 52, "rest of the network", sub="ends in scalar loss $L$",
                 w=30, h=12, kind="inert")
    d.arrow(xin, lin)
    d.arrow(lin, rest)

    up = d.box(72, 28, "upstream gradient",
               sub="$\\partial L/\\partial Z$ · $(m,\\ n_{out})$", w=28, h=12)
    d.arrow(rest, up, label="backward")

    dx = d.box(15, 28, "$\\partial L/\\partial X$",
               sub="$(m,\\ n_{in})$ — batch kept", w=26, h=12)
    d.arrow(up, dx, label="$\\times\\ W^{\\top}$")

    dw = d.box(37, 8, "$\\partial L/\\partial W$",
               sub="$= X^{\\top}\\,\\partial L/\\partial Z$ · $(n_{in}, n_{out})$"
                   "\nsummed over the batch",
               w=30, h=15, kind="key")
    db = d.box(72, 8, "$\\partial L/\\partial b$",
               sub="$= \\sum_i \\partial L/\\partial Z_{i}$ · $(n_{out},)$"
                   "\nsummed over the batch",
               w=30, h=15, kind="key")
    d.arrow(up, db)
    d.elbow(up, dw, y=18.5)

    d.elbow(xin, dw, x=-1, dashed=True)
    d.note(3.5, 41, "cached in the\nforward pass", italic=True, color=SOFT)

    d.finish(
        "backprop-linear.svg",
        "The backward pass of one linear layer. The upstream gradient arrives from everything after the\n"
        "layer, and each output is that gradient times a local term. The sharing rule sets the shapes:\n"
        "$X$ is per-example, so the batch dimension survives into $\\partial L/\\partial X$; $W$ and $b$ are shared across the\n"
        "batch, so theirs is contracted away. The dashed edge is why the forward pass caches $X$ at all.",
    )


def fig_training_step() -> None:
    """One training step end to end, with the silent-bug sites annotated."""
    d = Diagram(120, caption_lines=4)

    nodes = d.column(
        30, 119.5,
        [
            ("sample a batch", "token ids — (B, S)", "inert"),
            ("shift into inputs, labels", "ids[:, :-1] → predict ids[:, 1:]", "op"),
            ("forward pass", "logits — (B, S$-$1, V)", "op"),
            ("cross-entropy loss", "one scalar", "key"),
            ("loss.backward()", "gradients sum into .grad", "op"),
            ("clip the gradient norm", "caps one bad batch", "op"),
            ("optimizer.step()", "weights updated", "op"),
            ("optimizer.zero_grad()", "clear for the next step", "op"),
        ],
        gap=4.5, w=40, h=11,
    )
    d.elbow(nodes[-1], nodes[0], x=54, label="next step")

    d.note(57.5, 98.5, "bug 1 lives here: skip the shift and\n"
                       "the model learns to copy its input", italic=True)
    d.note(57.5, 83, "bugs 2–6: mask, reshape, norm,\nscale, RoPE — all in here",
           italic=True)
    d.note(57.5, 67.5, "the step-0 check: loss $\\approx \\ln V$;\n"
                       "below it, labels leak (bugs 1–2)", italic=True)
    d.note(57.5, 5.5, "skip this and every step re-applies\n"
                      "the gradients of all earlier steps", italic=True)

    d.finish(
        "training-step.svg",
        "One training step, end to end, with the places a silent bug shows up marked. Every seeded\n"
        "defect in this chapter lives in the top half and leaves the loop running: the loss falls, the\n"
        "curves look healthy, and the only tell is a number you can predict in advance — $\\ln V$ at step\n"
        "zero. The bottom half has its own classic: gradients accumulate until something clears them.",
    )


def fig_sampling_pipeline() -> None:
    """Logits to token, in the order that samples what you measured."""
    d = Diagram(89, caption_lines=3)

    d.column(
        28, 88.5,
        [
            ("next-token logits", "one score per token — $(V,)$", "inert"),
            ("apply penalties", "repetition / frequency, on logits", "op"),
            ("divide by temperature $T$", "$T<1$ sharpens · $T>1$ flattens", "op"),
            ("truncate", "top-$k$ · top-$p$ · min-$p$; rest to $-\\infty$", "op"),
            ("renormalise", "softmax over the survivors", "op"),
            ("sample", "one token id", "key"),
        ],
        gap=4.5, w=40, h=11,
    )

    d.note(54, 52, "truncate first and you sample from\na distribution you never measured",
           italic=True)
    d.note(54, 36.5, "$p=0.9$ on (0.60, 0.20, 0.12, 0.05, 0.03)\nkeeps three tokens",
           italic=True)

    d.finish(
        "sampling-pipeline.svg",
        "The order of the sampling pipeline, which is the part implementations get wrong. Penalties and\n"
        "temperature reshape the whole distribution while it is still logits; truncation then removes the\n"
        "tail; only the survivors are renormalised and sampled. Swapping any two stages still runs.",
    )


def fig_mixed_precision() -> None:
    """The bf16 mixed-precision training loop, format on every edge."""
    d = Diagram(76, caption_lines=4)

    master = d.box(22, 60, "fp32 master weights", sub="4 bytes / param",
                   w=32, h=15, kind="key")
    moments = d.box(22, 38, "Adam moments", sub="fp32 · 8 bytes / param",
                    w=32, h=15)
    step = d.box(22, 16, "optimizer step",
                 sub="reads grads and moments,\nwrites the master copy",
                 w=32, h=15)

    work = d.box(74, 60, "working weights", sub="bf16 · 2 bytes / param",
                 w=32, h=15)
    fwbw = d.box(74, 38, "forward + backward", sub="bf16 matmuls — the speed",
                 w=32, h=15)
    grads = d.box(74, 16, "gradients", sub="bf16 · 2 bytes / param",
                  w=32, h=15)

    d.arrow(master, work, label="cast")
    d.arrow(work, fwbw)
    d.arrow(fwbw, grads)
    d.arrow(grads, step)
    d.arrow(moments, step)
    d.elbow(step, master, x=-1, label="fp32 update")

    d.group([master, moments, step], "fp32 — updates accumulate here")
    d.group([work, fwbw, grads], "bf16 — throughput lives here")

    d.note(50, 1.5, "norms, softmax denominators, and loss reductions\n"
                    "stay in fp32 even inside the bf16 half",
           ha="center", italic=True, color=SOFT)

    d.finish(
        "mixed-precision.svg",
        "The mixed-precision loop. The right half is where the speed comes from — bf16 matmuls and\n"
        "halved memory traffic — and the left half is why it still converges: an update of $10^{-4}$ added\n"
        "to a weight of $1.0$ rounds to nothing in seven mantissa bits, so small updates can only\n"
        "accumulate in the fp32 copy. Total state: $4+2+2+8 = 16$ bytes per parameter, same as pure fp32.",
    )


def fig_request_lifecycle() -> None:
    """One request through a serving stack: prefill once, then the decode
    loop, with the KV cache growing one entry per lap."""
    d = Diagram(70, caption_lines=4)

    prompt = d.box(10, 52, "prompt", sub="S tokens", w=16, h=15, kind="inert")
    prefill = d.box(33, 52, "prefill", sub="one parallel pass\ncompute-bound",
                    w=24, h=15, kind="alt")
    decode = d.box(63, 52, "decode step", sub="one new token\nmemory-bound",
                   w=22, h=15)
    sample = d.box(88, 52, "sample", sub="token $t{+}1$", w=18, h=15)

    d.arrow(prompt, prefill)
    d.arrow(prefill, decode)
    d.arrow(decode, sample)
    d.elbow(sample, decode, y=62)

    cache = d.box(52, 14, "KV cache",
                  sub="S entries after prefill — grows by one per decode step",
                  w=78, h=14, kind="key")
    d.arrow((33, 44.5), (33, 21), label="write $K,V$ for all $S$")
    d.arrow((63, 21), (63, 44.5), label="read all $t$ entries")
    d.arrow((88, 44.5), (88, 21), label="append 1")

    d.group([prefill], "once per request")
    d.group([decode, sample], "decode — one lap per token, until EOS")

    d.finish(
        "request-lifecycle.svg",
        "The two regimes of one request. Prefill touches every prompt position in a single pass — high\n"
        "arithmetic intensity, compute-bound — and writes the cache. Then every generated token is a\n"
        "full read of the weights and of the cache to produce one token, which is why decode is\n"
        "memory-bound, and why the cache growing by one entry per lap is what eventually binds.",
    )


def fig_agent_loop() -> None:
    """The agent loop, with the context marked as the resource that grows."""
    d = Diagram(66, caption_lines=3)

    ctx = d.box(16, 48, "context", sub="goal, transcript,\ntool results",
                w=26, h=15, kind="key")
    model = d.box(50, 48, "model", sub="chooses an action", w=22, h=15)
    tool = d.box(82, 48, "tool call", sub="text the harness\nexecutes",
                 w=24, h=15)
    env = d.box(82, 14, "environment", sub="shell, files, web",
                w=24, h=15, kind="inert")
    obs = d.box(50, 14, "observation", sub="verbose, arrives\nuseful or not",
                w=26, h=15)

    d.arrow(ctx, model)
    d.arrow(model, tool)
    d.arrow(tool, env)
    d.arrow(env, obs)
    d.elbow(obs, ctx, x=-1, label="appended")

    d.note(50, 31, "every lap appends tokens —\nthe context only ever grows",
           ha="center", italic=True)
    d.note(50, 59, "or emit the final answer and stop", ha="center",
           italic=True, color=SOFT)

    d.finish(
        "agent-loop.svg",
        "The loop every agent runs. A tool call is ordinary generated text; the environment answers with\n"
        "an observation that is appended whether or not it turns out to matter. Nothing in the loop ever\n"
        "removes tokens, which is why context is the scarce resource and compaction has to be added.",
    )


def fig_mla_absorption() -> None:
    """MLA's absorption trick: the same score, with and without ever
    materialising the per-head keys."""
    d = Diagram(84, caption_lines=4)

    a1 = d.box(22, 68, "cached latent $c_t$", sub="512 + 64 per token per layer",
               w=34, h=15, kind="key")
    a2 = d.box(22, 46, "$k = W_{UK}\\,c_t$", sub="per-head $K$ rebuilt\nevery step",
               w=34, h=15)
    a3 = d.box(22, 22, "score $q^{\\top}k$", sub="$q = W_Q\\,h$", w=34, h=15)
    d.arrow(a1, a2, label="up-project")
    d.arrow(a2, a3)

    b1 = d.box(70, 68, "cached latent $c_t$", sub="512 + 64 per token per layer",
               w=34, h=15, kind="key")
    d.box(70, 46, "per-head $K$", sub="never formed", w=34, h=15, kind="ghost")
    b3 = d.box(70, 22, "score $h^{\\top}(W_Q^{\\top}W_{UK})\\,c_t$",
               sub="one fixed matrix, folded\ninto $W_Q$ offline", w=34, h=15)
    d.elbow(b1, b3, x=46, label="attend directly")

    d.group([a1, a2, a3], "as written — decompress, then attend")
    d.group([b1, b3], "as served — up-projection absorbed")

    d.note(46, 4, "the 64 rotary dims stay outside the fold —\n"
                  "a position-dependent $R_m$ cannot be pre-multiplied",
           ha="center", italic=True, color=SOFT)

    d.finish(
        "mla-absorption.svg",
        "The identity that makes MLA cheap at inference: $q^{\\top}k = (W_Qh)^{\\top}(W_{UK}c) = h^{\\top}(W_Q^{\\top}W_{UK})\\,c$. The\n"
        "bracketed product is a fixed matrix, computed once offline, so attention runs directly against\n"
        "the cached latent and the per-head keys are never rebuilt. The value side folds into $W_O$ the\n"
        "same way. Only the 64 decoupled rotary dimensions sit outside, because a rotation depends on position.",
    )


def fig_verifier_vote() -> None:
    """Sampling k times pays off very differently with and without a
    verifier."""
    d = Diagram(68, caption_lines=3)

    top = d.box(50, 58, "draw $k$ samples", sub="independent, temperature $> 0$",
                w=36, h=13)
    ver = d.box(22, 36, "verifier", sub="tests pass? answer matches?",
                w=32, h=13)
    vote = d.box(78, 36, "majority vote", sub="most common final answer",
                 w=32, h=13)
    d.arrow(top, ver, label="checker exists", shift=(-3, 1))
    d.arrow(top, vote, label="no checker", shift=(3, 1))

    win = d.box(22, 14, "ship any passing sample",
                sub="pass@$k$ = $1-(1-p)^k$", w=34, h=13, kind="key")
    ceil = d.box(78, 14, "modal-answer ceiling",
                 sub="does not move with $k$", w=34, h=13, kind="warn")
    d.arrow(ver, win)
    d.arrow(vote, ceil)

    d.note(22, 3.5, "$p=0.2$: 89% by ten samples", ha="center", italic=True,
           color=SOFT)
    d.note(78, 3.5, "more samples cannot raise it", ha="center", italic=True,
           color=SOFT)

    d.finish(
        "verifier-vote.svg",
        "Why verifiable domains behave differently. With a checker, any single correct sample can be\n"
        "found and shipped, so success is pass@$k$ and climbs geometrically. Without one, samples must be\n"
        "aggregated by voting, which is capped at how often the modal answer is right — flat in $k$.",
    )


def fig_activations() -> None:
    """The four activations, and — the panel that actually matters — their
    derivatives, which is where sigmoid loses."""
    x = np.linspace(-5.0, 5.0, 1201)

    sig = 1.0 / (1.0 + np.exp(-x))
    tanh = np.tanh(x)
    relu = np.maximum(x, 0.0)
    swish = x * sig

    d_sig = sig * (1.0 - sig)
    d_tanh = 1.0 - tanh**2
    d_relu = (x > 0).astype(float)
    d_swish = sig + swish * (1.0 - sig)

    curves = [
        (r"sigmoid $\sigma$", sig, d_sig, BLUE),
        (r"$\tanh$", tanh, d_tanh, VIOLET),
        ("ReLU", relu, d_relu, ORANGE),
        (r"Swish $x\,\sigma(x)$", swish, d_swish, TEAL),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    for label, f, _, colour in curves:
        axes[0].plot(x, f, color=colour, linewidth=1.8, label=label)
    axes[0].axhline(0.0, color=MUTED, linewidth=0.8)
    axes[0].set_ylim(-1.9, 3.2)
    axes[0].set_title("The functions")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$f(x)$")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].annotate(
        "saturated: flat here, so a change\nin $x$ barely moves the output",
        xy=(-3.6, -0.98), xytext=(-1.9, -1.78), fontsize=8.5, color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9),
    )

    # Same four series, same four colours, so the left panel's legend serves
    # both — a second copy here would only crowd the annotations.
    axes[1].axvspan(-5.0, 0.0, color=ORANGE, alpha=0.07, zorder=0)
    for label, _, d, colour in curves:
        axes[1].plot(x, d, color=colour, linewidth=1.8, label=label)
    axes[1].axhline(0.25, color=RED, linewidth=1.0, linestyle="--")
    axes[1].text(2.15, 0.34, rf"$\sigma'$ never exceeds {d_sig.max():.2f}",
                 fontsize=9, color=RED)
    axes[1].text(-4.8, 1.30,
                 "ReLU$'$ is exactly 0 across this half —\n"
                 "a unit stuck here never recovers",
                 fontsize=8.5, color=MUTED, va="top")
    axes[1].set_ylim(-0.05, 1.40)
    axes[1].set_title("Their derivatives — the panel that matters")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$f'(x)$")

    ten = d_sig.max() ** 10
    _finish(
        fig,
        "activations.svg",
        "Left: the four functions, sharing the legend with the panel beside them. Right: their derivatives, which is the panel to\n"
        f"remember, because the backward pass multiplies by the derivative rather than the function. Sigmoid's peaks at {d_sig.max():.2f} and\n"
        f"falls away fast, so ten stacked sigmoid layers scale an incoming gradient by at most {ten:.1e} and training stalls. tanh peaks\n"
        f"at {d_tanh.max():.1f} and is zero-centred, which is why it outlived sigmoid, but it still saturates. ReLU's derivative is exactly 0 or 1 —\n"
        "no shrinkage on the positive side, no gradient at all on the negative side, which is the dying-ReLU failure. Swish stays\n"
        "smooth and slightly negative just below the origin, so a unit there keeps a usable gradient.",
    )

def fig_attention_weighting() -> None:
    """What attention computes, before any matrix notation: score every pair,
    normalise the scores into weights, average the values with them."""
    d = Diagram(122, caption_lines=4)

    tokens = ["The", "cat", "sat", "on", "the"]
    # A plausible causal row for the final position, which is about to predict
    # "mat": most of the mass on the subject and the preposition.
    weights = [0.05, 0.34, 0.21, 0.32, 0.08]
    assert abs(sum(weights) - 1.0) < 1e-9

    d.note(0, 119, "One position's view: it is about to predict the word after "
                   '"on the"', color=INK, scale=PT_LABEL)

    out = d.box(78, 88, "output", sub=r"$\sum_j w_j\,v_j$", w=24, h=14, kind="key")

    ys = [110, 102, 94, 86, 78]
    for tok, w, y in zip(tokens, weights, ys):
        node = d.box(13, y, f'"{tok}"', w=22, h=7)
        # The bar is the weight, drawn to scale; the arrow carries it onward.
        d.span(27, 27 + 34 * w, y, h=3.4, kind="alt")
        d.note(27 + 34 * w + 1.5, y, f"{w:.2f}", color=MUTED)
        d.arrow(node, out, width=0.6 + 6.0 * w, color=SOFT)

    d.note(13, 70, "every position it may see\noffers a key and a value",
           ha="center", color=SOFT, italic=True)
    d.note(44, 70, "scores, softmaxed so the\nfive weights sum to 1",
           ha="center", color=SOFT, italic=True)

    d.note(0, 60, "And every position does this at once — one row each",
           color=INK, scale=PT_LABEL)
    d.note(0, 54, "row: the position attending    ·    column: the position attended to",
           color=SOFT, italic=True)

    # The S x S table: the same row, plus every other position's row. Causal,
    # so each row j spreads its mass over positions 0..j only.
    rows = [
        [1.00, None, None, None, None],
        [0.38, 0.62, None, None, None],
        [0.21, 0.44, 0.35, None, None],
        [0.12, 0.29, 0.27, 0.32, None],
        weights,
    ]
    x0, cell, top = 26.0, 7.2, 40.0
    for r, row in enumerate(rows):
        y = top - r * cell
        d.note(x0 - 2.0, y, f'"{tokens[r]}"', ha="right", color=MUTED)
        for c, w in enumerate(row):
            x = x0 + c * cell
            if w is None:
                d.span(x, x + cell - 0.6, y, h=cell - 0.6, kind="inert")
            else:
                d.ax.add_patch(mpatches.Rectangle(
                    (x, y - (cell - 0.6) / 2), cell - 0.6, cell - 0.6,
                    facecolor=TEAL, alpha=0.12 + 0.78 * w, edgecolor=SOFT,
                    linewidth=0.5, zorder=2))
    for c, tok in enumerate(tokens):
        d.note(x0 + c * cell + (cell - 0.6) / 2, top + cell * 0.75, f'"{tok}"',
               ha="center", color=MUTED)

    d.note(x0 + 5 * cell + 3.5, top - 4 * cell, "this row is\nthe view above",
           color=MUTED, italic=True)
    d.note(x0 + 5 * cell + 3.5, top - 0.9 * cell,
           "grey cells are the future,\nblocked by the causal mask",
           color=SOFT, italic=True)

    d.finish(
        "attention-weighting.svg",
        "Attention before any matrix notation. Every position scores every position it is allowed\n"
        "to see; softmax turns that row of scores into weights summing to one; the output is those\n"
        "weights applied to the value vectors — a weighted average, not a selection. Doing it for\n"
        "all positions at once gives the table below, which is what $QK^{\\top}$ computes in one matmul.",
    )
def fig_collectives() -> None:
    """The four collectives every parallelism strategy is spelled with, as
    what each device holds before and after."""
    d = Diagram(96, caption_lines=4)

    ops = [
        ("broadcast", ["$A$", "--", "--"], ["$A$", "$A$", "$A$"],
         "one device's tensor to all", "$N$"),
        ("all-reduce", ["$A$", "$B$", "$C$"],
         [r"$\Sigma$", r"$\Sigma$", r"$\Sigma$"],
         "sum, result on every device", r"$2N(P{-}1)/P$"),
        ("all-gather", ["$A$", "$B$", "$C$"], ["$ABC$", "$ABC$", "$ABC$"],
         "concatenate every shard onto every device", r"$N(P{-}1)/P$"),
        ("reduce-scatter", ["$A$", "$B$", "$C$"],
         [r"$\Sigma_1$", r"$\Sigma_2$", r"$\Sigma_3$"],
         "sum, each device keeps one shard", r"$N(P{-}1)/P$"),
    ]

    d.note(24, 92, "before", ha="center", color=SOFT, italic=True)
    d.note(74, 92, "after", ha="center", color=SOFT, italic=True)
    d.note(100, 92, r"$\Sigma = A{+}B{+}C$", ha="right", color=MUTED)
    for i, x in enumerate((10, 24, 38)):
        d.note(x, 86, f"GPU {i}", ha="center", color=SOFT)
    for i, x in enumerate((60, 74, 88)):
        d.note(x, 86, f"GPU {i}", ha="center", color=SOFT)

    for row, (name, before, after, what, cost) in enumerate(ops):
        y = 70 - row * 20
        # Names sit above their row rather than beside it: a left-hand label
        # column would either crowd the devices or squeeze them off the canvas.
        d.note(0, y + 8.5, name, color=INK, scale=PT_LABEL)
        d.note(23, y + 8.5, f"{what}   ·   moves {cost} per device",
               color=SOFT, italic=True)

        for x, cell in zip((10, 24, 38), before):
            kind = "ghost" if cell == "--" else "op"
            d.box(x, y, "" if cell == "--" else cell, w=12, h=9, kind=kind)
        for x, cell in zip((60, 74, 88), after):
            d.box(x, y, cell, w=12, h=9, kind="key")

        d.arrow((45.5, y), (53.5, y))

    d.finish(
        "collectives.svg",
        "The four collectives, as what each of three devices holds before and after. Every parallelism\n"
        "strategy is spelled with these, and the cost column is why: $N$ is the tensor size and $P$ the device\n"
        "count, so an all-reduce moves roughly $2N$ per device and an all-gather roughly $N$. The recurring\n"
        r"$(P{-}1)/P$ is what an optimal ring achieves, passing data onward in $P{-}1$ hops.",
    )


def fig_adam_two_problems() -> None:
    """The two things wrong with plain SGD that Adam's two moments fix."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # ---- Problem 1: the per-step gradient is mostly noise ----------------
    # One parameter, 60 steps. The true descent direction is steady, but each
    # step sees it through one minibatch, so the raw signal changes sign
    # constantly and stepping straight along it wastes most of the motion.
    rng = np.random.default_rng(4)
    steps = np.arange(60)
    true_g = -1.0
    raw = true_g + rng.normal(0.0, 1.35, steps.size)

    beta = 0.9
    ema, acc = [], 0.0
    for g in raw:
        acc = beta * acc + (1 - beta) * g
        ema.append(acc / (1 - beta ** (len(ema) + 1)))  # bias-corrected
    ema = np.array(ema)
    flips = int(np.sum(np.sign(raw[1:]) != np.sign(raw[:-1])))

    axes[0].axhline(0.0, color=MUTED, linewidth=0.8)
    axes[0].axhline(true_g, color=GREEN, linewidth=1.2, linestyle="--",
                    label="the direction that actually helps")
    axes[0].plot(steps, raw, "o-", color=RED, markersize=2.8, linewidth=1.0,
                 alpha=0.75, label="raw gradient, one minibatch each")
    axes[0].plot(steps, ema, color=BLUE, linewidth=2.0,
                 label=r"first moment $\hat m$ — a running average")
    axes[0].set_title("Problem 1: the gradient is noisy")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("gradient for one parameter")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=1)
    axes[0].set_ylim(-5.0, 4.6)
    axes[0].text(1, -4.5,
                 f"the raw signal changes sign {flips} times in 60 steps;\n"
                 "the average never does",
                 fontsize=8.5, color=MUTED)

    # ---- Problem 2: parameters on wildly different scales ----------------
    names = ["embed", "attn $W_Q$", "attn $W_O$", "FFN up", "FFN down",
             r"norm $\gamma$"]
    grads = np.array([3.0e-4, 8.0e-3, 1.2e-2, 4.0e-1, 9.0e-1, 5.0e-3])
    # Adam divides the smoothed gradient by the root of its own second moment,
    # so a steady gradient of any size produces a step of about one unit.
    adam_step = grads / np.sqrt(grads**2)

    idx = np.arange(len(names))
    axes[1].bar(idx - 0.2, grads, width=0.4, color=RED, label="raw gradient")
    axes[1].bar(idx + 0.2, adam_step, width=0.4, color=GREEN,
                label=r"Adam step $\hat m/\sqrt{\hat v}$")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-4, 60.0)
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(names, fontsize=8, rotation=18, ha="right")
    axes[1].set_ylabel("magnitude (log scale)")
    axes[1].set_title("Problem 2: one learning rate cannot fit all")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    axes[1].text(
        2.55, 4.0,
        f"raw gradients span {grads.max() / grads.min():.0f}$\\times$; "
        "after the division every step is 1",
        fontsize=8.5, color=MUTED, ha="center",
    )

    _finish(
        fig,
        "adam-two-problems.svg",
        "Left: one parameter over 60 steps. Each step sees the gradient through a single minibatch, so the raw signal changes sign\n"
        "constantly even though the direction that helps is steady. Stepping straight along it wastes most of the motion; the first\n"
        "moment is a running average that keeps the consistent part and cancels the rest. Right: gradient magnitudes across a real\n"
        "network span orders of magnitude, so one learning rate is far too large for some tensors and far too small for others.\n"
        "Dividing by the root of the second moment normalises every step to about one unit, which is what makes Adam insensitive\n"
        "to per-tensor scale — and what costs two extra numbers per parameter.",
    )
FIGURES = [
    fig_softmax_scaling,
    fig_activations,
    fig_causal_mask,
    fig_rope,
    fig_param_breakdown,
    fig_kv_cache,
    fig_training_memory,
    fig_lr_schedules,
    fig_scaling_laws,
    fig_arithmetic_intensity,
    fig_sampling,
    fig_precision_formats,
    fig_speculative,
    fig_posttraining_map,
    fig_attention_dataflow,
    fig_attention_weighting,
    fig_collectives,
    fig_adam_two_problems,
    fig_tokenizer_tradeoff,
    fig_kv_cache_schemes,
    fig_attention_patterns,
    fig_fp8_scaling,
    fig_muon,
    fig_pd_disaggregation,
    fig_grpo_advantage,
    fig_moe,
    fig_test_time_compute,
    fig_sparse_attention,
    fig_agent_horizon,
    fig_backprop_linear,
    fig_training_step,
    fig_sampling_pipeline,
    fig_mixed_precision,
    fig_request_lifecycle,
    fig_agent_loop,
    fig_mla_absorption,
    fig_verifier_vote,
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        figure()


if __name__ == "__main__":
    main()
