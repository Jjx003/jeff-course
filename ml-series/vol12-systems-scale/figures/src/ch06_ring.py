"""Chapter 6, Section 6: when does ring attention hide its communication?

One ring step, one layer, per GPU: attend a chunk of c queries to a chunk of
c keys/values (all h heads, model width D = h d = 4096, bf16, no mask):
    compute  = 4 c^2 D FLOPs  at the A100's 312 TFLOP/s peak,
    transfer = K and V chunks = 2 * c * D * 2 bytes = 4 c D bytes
at the per-direction link bandwidths of Chapter 5: NVLink 300 GB/s inside
a server, one HDR InfiniBand NIC 25 GB/s between servers.
Crossovers at c = P / B tokens.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
P, D = 312e12, 4096
c = np.logspace(np.log10(128), np.log10(131072), 300)
comp = 4 * c**2 * D / P
fig, ax = lm.figure("text", aspect=0.56)
ax.plot(c, comp * 1e6, color=lm.ACCENT, lw=2.0)
for B, col, name, dy in [(300e9, lm.BLUE, "send K, V over NVLink", (125000, 300, "right")), (25e9, lm.CORAL, "send K, V over InfiniBand", (150, 2500, "left"))]:
    t = 4 * c * D / B
    ax.plot(c, t * 1e6, color=col, lw=1.5, ls="--")
    cs = P / B
    ts = 4 * cs * D / B * 1e6
    ax.plot([cs], [ts], "o", ms=4.5, color=col, zorder=5)
    ax.axvline(cs, color=col, lw=0.5, ls=":", ymax=0.0)
    if B > 1e11:
        ax.text(cs * 1.3, ts * 0.4, f"$c = P/B$ = {cs:,.0f}", color=col, fontsize=7.6, va="top")
    else:
        ax.text(cs / 1.3, ts * 2.5, f"$c = P/B$ = {cs:,.0f}", color=col, fontsize=7.6, ha="right",
                va="bottom")
    ax.text(dy[0], dy[1], name, color=col, fontsize=7.8, ha=dy[2])
lm.annotate(ax, "attend (compute), $4c^2d/P$", (40000, 4 * 40000**2 * D / P * 1e6),
            (160, 2.2e5), color=lm.ACCENT, va="center")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([2**k for k in range(7, 18, 2)])
ax.set_xticklabels(["128", "512", "2K", "8K", "32K", "128K"])
ax.set_xlabel("chunk length $c$ per GPU (tokens)")
ax.set_ylabel("time per ring step, one layer ($\\mu$s)")
ax.set_ylim(0.5, 1e6)
ax.set_yticks([1, 1e2, 1e4, 1e6]); ax.set_yticklabels(["1", "100", "10$^4$", "10$^6$"])
lm.save(fig, __file__, "ch06_ring")
