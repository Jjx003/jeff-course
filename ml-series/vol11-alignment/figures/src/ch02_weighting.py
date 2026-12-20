"""Ch 2: how the choice of loss normalisation weights examples and tokens.

A synthetic batch of eight examples whose response lengths span 12 to 800
tokens. (a) Each example's share of the batch loss (and so of the gradient)
when the loss is averaged over all response tokens in the batch ("token
mean") versus averaged per example and then over examples ("sequence mean").
(b) The weight that one token of each example receives under each scheme.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

L = np.array([12, 30, 55, 90, 150, 260, 450, 800])
B = len(L)
share_tok = L / L.sum()
share_seq = np.full(B, 1 / B)
w_tok = np.full(B, 1 / L.sum())
w_seq = 1 / (B * L)
print("sum L", L.sum(), "shares tok", share_tok.round(3))
print("per-token weight ratio shortest/longest (seq mean):", w_seq[0] / w_seq[-1])

fig, (a1, a2) = lm.figure("text", aspect=0.48, ncols=2,
                          gridspec_kw=dict(wspace=0.38))
x = np.arange(B)
wd = 0.38
a1.bar(x - wd / 2, share_tok, wd, color=lm.ACCENT, label="token mean")
a1.bar(x + wd / 2, share_seq, wd, color=lm.CORAL, label="sequence mean")
a1.set_xticks(x)
a1.set_xticklabels([str(v) for v in L], fontsize=7)
a1.set_xlabel("response length of example (tokens)", fontsize=8)
a1.set_ylabel("share of the batch's loss", fontsize=8)
a1.set_ylim(0, 0.48)
a1.set_title("(a) weight per example", loc="left", fontsize=8.5)
a1.text(7.25, share_tok[-1] + 0.015, f"{share_tok[-1]:.0%}", ha="center",
        fontsize=7, color=lm.ACCENT)
a1.text(-0.2, share_tok[0] + 0.015, f"{share_tok[0]:.1%}", ha="center",
        fontsize=7, color=lm.ACCENT)
a1.axhline(1 / B, color=lm.CORAL, lw=0.6, ls=(0, (2, 2)), zorder=0)
a1.text(3.4, 1 / B + 0.02, "1/8 each", fontsize=7, color=lm.CORAL)
a1.text(0.0, 0.43, "token mean", color=lm.ACCENT, fontsize=7.5)
a1.text(0.0, 0.39, "sequence mean", color=lm.CORAL, fontsize=7.5)

a2.plot(L, w_tok, color=lm.ACCENT, marker="o", ms=3.5)
a2.plot(L, w_seq, color=lm.CORAL, marker="o", ms=3.5)
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_xlabel("response length of example (tokens)", fontsize=8)
a2.set_ylabel("weight on one of its tokens", fontsize=8)
a2.set_title("(b) weight per token", loc="left", fontsize=8.5)
a2.text(15, w_tok[0] * 0.7, "token mean:\n" + r"$1/\sum_n T_n$ for every token", color=lm.ACCENT,
        fontsize=7, va="top", linespacing=1.3)
a2.text(24, 1.05e-2, "sequence mean:\n" + r"$1/(B\,T_n)$", color=lm.CORAL, fontsize=7,
        va="bottom", linespacing=1.3)
a2.annotate("", xy=(1000, w_seq[-1]), xytext=(1000, w_seq[0]),
            arrowprops=dict(arrowstyle="<->", color=lm.GRAY, lw=0.7))
a2.plot([12, 1000], [w_seq[0], w_seq[0]], color=lm.GRAY, lw=0.5, ls=(0, (2, 2)))
a2.text(880, 1.3e-3, f"{w_seq[0]/w_seq[-1]:.0f}" + r"$\times$", ha="right", fontsize=7.5, color=lm.INK)
a2.set_ylim(8e-5, 4e-2)
a2.set_xlim(9, 1250)
a2.set_xticks([10, 100, 1000])
a2.set_xticklabels(["10", "100", "1000"])
lm.save(fig, __file__, "ch02_weighting")
