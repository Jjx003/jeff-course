"""Chapter 5, opening: the two walls (memory and time) for a GPT-3-sized run.

GPT-3: N = 175e9 parameters, D = 300e9 tokens -> C = 6ND = 3.15e23 FLOPs.
A100: 312 TFLOP/s dense bf16 peak; we assume 40% MFU and perfect scaling.
Model states with mixed-precision Adam: 16N bytes = 2.8 TB -> at least 35
GPUs of 80 GB just to hold them (activations not included).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="424949")
C = 6 * 175e9 * 300e9
P, mfu = 312e12, 0.40
day = 86400.0
g = np.logspace(0, np.log10(8192), 200)
days = C / (P * mfu * g) / day
min_gpus = 16 * 175e9 / 80e9

fig, ax = lm.figure("text", aspect=0.6)
ax.axvspan(0.8, min_gpus, color=lm.CORAL, alpha=0.10, lw=0)
ax.axvline(min_gpus, color=lm.CORAL, lw=0.8, ls="--")
ax.text(np.sqrt(0.8 * min_gpus), 110, "model states\ndon't fit\n(< 35 GPUs)", ha="center",
        va="center", fontsize=8, color=lm.CORAL)
ax.plot(g, days, color=lm.ACCENT, lw=2)
for y, lab in [(365, "a year"), (30, "a month"), (7, "a week")]:
    ax.axhline(y, color=lm.GRAY, lw=0.5, ls=":", zorder=0)
    ax.text(8192 * 1.12, y, lab, va="center", ha="left", fontsize=7.6, color="#666666")
pts = [(1, "one GPU:\n%.0f years" % (C / (P * mfu) / day / 365), (6, 16000)),
       (1024, "1,024 GPUs:\n%.0f days" % (C / (P * mfu * 1024) / day), (2600, 110))]
for x, lab, xt in pts:
    y = C / (P * mfu * x) / day
    ax.plot([x], [y], "o", color=lm.ACCENT, ms=4.5, zorder=5)
    lm.annotate(ax, lab, (x, y), xt)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 8192); ax.set_ylim(2, 6e4)
ax.set_xticks([1, 8, 64, 512, 4096]); ax.set_xticklabels(["1", "8", "64", "512", "4096"])
ax.set_yticks([10, 100, 1000, 10000]); ax.set_yticklabels(["10", "100", "1,000", "10,000"])
ax.set_xlabel("number of A100 GPUs")
ax.set_ylabel("days to train (ideal scaling, 40% MFU)")
lm.save(fig, __file__, "ch05_walls")
print(C, C / (P * mfu) / day / 365, C / (P * mfu * 1024) / day)
