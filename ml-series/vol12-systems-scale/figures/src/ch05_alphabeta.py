"""Chapter 5, Section 1: the latency-bandwidth model t(n) = alpha + n / B.

Bandwidths are published per-GPU, per-direction peaks for an A100 server:
NVLink 3 (300 GB/s each way) and one 200 Gb/s HDR InfiniBand NIC (25 GB/s).
Latencies are ILLUSTRATIVE round numbers (5 us and 10 us); real values
depend on the software stack and the size of the cluster.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="424949")
links = [("NVLink (inside a server)", 5e-6, 300e9, lm.ACCENT),
         ("InfiniBand (between servers)", 10e-6, 25e9, lm.CORAL)]
n = np.logspace(2, 10.3, 400)

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2)
fig.subplots_adjust(wspace=0.32)
for name, alpha, B, c in links:
    t = alpha + n / B
    a1.plot(n, t * 1e3, color=c)
    a2.plot(n, n / t / 1e9, color=c)
    nh = alpha * B
    a2.plot([nh], [B / 2 / 1e9], "o", color=c, ms=4, zorder=5)
    a2.axhline(B / 1e9, color=c, lw=0.6, ls=":")
a1.axhline(5e-3, color=lm.ACCENT, lw=0.5, ls=":")
a1.text(2e2, 5e-3 / 1.15, r"latency floor $\alpha$ (NVLink)", fontsize=7.6, color="#555555", va="top")
a1.text(1.5e7, 6, "InfiniBand", color=lm.CORAL, fontsize=8, ha="right")
a1.text(1.5e9, 1.2, "NVLink", color=lm.ACCENT, fontsize=8, ha="left")
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlabel("message size $n$ (bytes)")
a1.set_ylabel("time to send (ms)")
a1.set_title("(a) time, $t = \\alpha + n/B$", loc="left")
a1.set_xticks([1e3, 1e6, 1e9]); a1.set_xticklabels(["1 KB", "1 MB", "1 GB"])
a1.set_ylim(1.5e-3, 3e2)

def ann(ax, text, xy, xytext, color, **kw):
    ax.annotate(text, xy=xy, xytext=xytext, color=color,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, shrinkA=2, shrinkB=3,
                                connectionstyle="arc3,rad=0.15"), **kw)
a2.set_xscale("log"); a2.set_yscale("log")
a2.set_xlabel("message size $n$ (bytes)")
a2.set_ylabel("achieved bandwidth (GB/s)")
a2.set_title("(b) achieved bandwidth, $n/t$", loc="left")
a2.set_xticks([1e3, 1e6, 1e9]); a2.set_xticklabels(["1 KB", "1 MB", "1 GB"])
a2.set_ylim(0.01, 900)
a2.text(2e2, 300 * 1.25, "300 GB/s peak", fontsize=7.6, color=lm.ACCENT, ha="left")
a2.text(2e2, 25 * 1.25, "25 GB/s peak", fontsize=7.6, color=lm.CORAL, ha="left")
ann(a2, "half of peak at\n$n = \\alpha B = 1.5$ MB", (1.5e6, 150), (6e6, 62), color=lm.ACCENT, va="center", fontsize=7.6)
ann(a2, "half of peak at\n$n = \\alpha B = 250$ KB", (2.5e5, 12.5), (1.2e6, 1.6), color=lm.CORAL, va="center", fontsize=7.6)
lm.save(fig, __file__, "ch05_alphabeta")
