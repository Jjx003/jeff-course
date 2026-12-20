"""Chapter 7, Section 2: a long prompt arrives in the middle of decoding.

Idealised step-time model (max of FLOP time and byte time, A100 peaks,
LLaMA-7B shape, bf16). 32 sequences are decoding, each with about 1,000
cached tokens. At t = 60 ms a request with a 4,000-token prompt arrives.
(a) The prompt is prefilled in one step, during which nobody decodes.
(b) Chunked prefill: each step carries the 32 decode tokens plus the next
    512 prompt tokens.
Each bar is one step; its height is the gap between consecutive tokens seen
by every decoding user. The star marks the new request's first token.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BETA = 312e12, 2.0e12
N, L, D = 6.7e9, 32, 4096
KV = 2 * L * D * 2
BDEC, CTX, PROMPT, ARRIVE, T_END = 32, 1000, 4000, 60.0, 420.0


def step_time(n_dec, ctx, chunk=0, start=0):
    """Decode n_dec sequences (ctx cached tokens each) plus prompt tokens
    start..start+chunk-1 of one new request."""
    flops = 2 * N * (n_dec + chunk) + 4 * L * D * ctx * n_dec
    flops += 4 * L * D * chunk * (start + chunk / 2)       # chunk attends to its prefix
    byts = 2 * N + n_dec * ctx * KV + start * KV            # weights, caches, prompt prefix
    return max(flops / P, byts / BETA) * 1e3                # ms


def simulate(chunk):
    t, ctx, done, steps, first = 0.0, CTX, 0, [], None
    while t < T_END:
        if t >= ARRIVE and done < PROMPT:
            c = PROMPT - done if chunk is None else min(chunk, PROMPT - done)
            ndec = 0 if chunk is None else BDEC
            dt = step_time(ndec, ctx, c, done)
            steps.append((t, dt, "prefill" if chunk is None else "mixed"))
            done += c
            if done >= PROMPT:
                first = t + dt
        else:
            dt = step_time(BDEC + (1 if done >= PROMPT else 0), ctx)
            steps.append((t, dt, "decode"))
        if not (chunk is None and steps[-1][2] == "prefill"):
            ctx += 1
        t += dt
    return steps, first


fig, axes = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.1), sharex=True,
                         gridspec_kw=dict(hspace=0.45))
for ax, chunk, title in [(axes[0], None, "(a) prefill the whole prompt in one step"),
                         (axes[1], 512, "(b) chunked prefill, 512 prompt tokens per step")]:
    steps, first = simulate(chunk)
    prev_end = 0
    for (t0, dt, kind) in steps:
        col = {"decode": lm.ACCENT, "prefill": lm.CORAL, "mixed": lm.GOLD}[kind]
        h = dt
        if kind == "prefill":
            # decoders get no token during this step; their gap is this step plus the next
            ax.bar(t0, h, width=dt, align="edge", color=col, alpha=0.85, ec="white", lw=0.3)
        else:
            ax.bar(t0, h, width=dt, align="edge", color=col, alpha=0.85, ec="white", lw=0.3)
    ax.plot(first, 3, marker="*", ms=10, color=lm.GREEN, mec="white", mew=0.5,
            clip_on=False, zorder=6)
    ax.annotate(f"new request's first token\n({first - ARRIVE:.0f} ms after arrival)",
                xy=(first, 3), xytext=(first + 25, 120 if chunk is None else 95),
                fontsize=7.5, color=lm.GREEN,
                arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=0.8))
    ax.axvline(ARRIVE, color=lm.GRAY, lw=0.7, ls=":")
    ax.set_ylim(0, 200)
    ax.set_xlim(0, T_END)
    ax.set_ylabel("gap between\ntokens (ms)", fontsize=8)
    ax.set_title(title, loc="left", fontsize=8.5)
    if chunk is None:
        big = [s for s in steps if s[2] == "prefill"][0]
        ax.text(big[0] + big[1] / 2, big[1] / 2, f"one {big[1]:.0f} ms step:\nno token for anyone",
                ha="center", va="center", fontsize=8, color="white")
        ax.text(ARRIVE - 4, 160, "prompt\narrives", ha="right", fontsize=7.5, color=lm.GRAY)
        d = [s for s in steps if s[2] == "decode"][0][1]
        ax.text(4, d + 10, f"decode steps:\n{d:.1f} ms", ha="left", fontsize=7.5, color=lm.ACCENT)
    else:
        m = [s for s in steps if s[2] == "mixed"]
        ax.text(m[len(m) // 2][0] + 10, max(s[1] for s in m) + 8,
                f"{len(m)} steps of {min(s[1] for s in m):.0f}--{max(s[1] for s in m):.0f} ms",
                ha="center", fontsize=7.5, color=lm.GOLD)
axes[1].set_xlabel("time (ms)")
lm.save(fig, __file__, "ch07_chunked")
