"""Chapter 7, Section 7: speculative decoding under load.

Idealised step-time model (max of FLOP time and byte time; A100 peaks;
LLaMA-7B shape with 8 KV heads, bf16, contexts of 512 tokens). The draft
model is taken to be 20 times smaller (N/20 parameters, 1/8 of the KV bytes
per token) and is costed with the same model.
Plain decoding: one step for B tokens. Speculative decoding with gamma
drafts: gamma draft steps, then one target step that scores B(gamma + 1)
positions. Each round yields (1 - alpha^(gamma+1)) / (1 - alpha) tokens per
sequence on average (acceptances independent, Vol. 8 Ch. 6).
Curves: speedup with the best gamma in 0..8 at each batch size (gamma = 0
means "don't speculate"); numbers above the curves: the best gamma.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, BETA, MEM = 312e12, 2.0e12, 80e9
N, L, D = 6.7e9, 32, 4096
K = 2 * L * D * 2 / 4
C = 512
ND, KD = N / 20, K / 8


def t_step(n, k, B, tokens_per_seq):
    flops = 2 * n * B * tokens_per_seq + 4 * L * C * D * B * tokens_per_seq * (n / N)
    byts = 2 * n + B * C * k
    return max(flops / P, byts / BETA)


def speedup(B, alpha, gamma):
    plain = t_step(N, K, B, 1)
    if gamma == 0:
        return 1.0
    spec = gamma * t_step(ND, KD, B, 1) + t_step(N, K, B, gamma + 1)
    tokens = (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return tokens * plain / spec


Bs = np.unique(np.round(np.logspace(0, np.log10(900), 120)).astype(int))
fig, ax = lm.figure("text", aspect=0.6)
for alpha, col in [(0.8, lm.GREEN), (0.6, lm.BLUE)]:
    best = [max(range(0, 9), key=lambda g: speedup(B, alpha, g)) for B in Bs]
    sp = [speedup(B, alpha, g) for B, g in zip(Bs, best)]
    fixed = [speedup(B, alpha, 4) for B in Bs]
    ax.plot(Bs, sp, color=col, lw=1.8)
    ax.plot(Bs, fixed, color=col, lw=1.0, ls="--", alpha=0.8)
    for Bm in [1, 16, 64, 128, 256, 600]:
        i = int(np.argmin(np.abs(Bs - Bm)))
        off = 0.09 if alpha == 0.8 else -0.2
        ax.text(Bs[i], sp[i] + off, f"{best[i]}", color=col, fontsize=7, ha="center")
    ax.text(1.0, sp[0] + 0.32, f"$\\alpha={alpha}$", color=col, fontsize=8)
    print(alpha, [(int(b), g, round(s, 2)) for b, g, s in zip(Bs, best, sp) if b in (1, 8, 32, 64, 128, 256, 512, 900)])
    print("fixed4", [(int(b), round(s, 2)) for b, s in zip(Bs, fixed) if b in (1, 64, 128, 256, 512, 900)])
ax.axhline(1, color=lm.GRAY, lw=0.8)
ax.text(1.1, 0.86, "no gain", color=lm.GRAY, fontsize=7.5, va="top")
ax.text(420, 1.95, "dashed: always\ndraft 4 tokens", color=lm.INK, fontsize=7.5, ha="center")
ax.set_xscale("log")
ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
ax.set_xlim(0.8, 1000); ax.set_ylim(0.4, 3.6)
ax.set_xlabel("batch size $B$ (sequences decoding together)")
ax.set_ylabel("speedup over plain decoding")
lm.save(fig, __file__, "ch07_specbatch")
