"""Chapter 4, Section 5: when does optimizer offloading pay?

Model (no overlap assumed, so this is pessimistic):
  GPU compute per optimizer step:  6 N T / F         (T tokens per step)
  offload overhead per step:       4N / beta_pcie    (bf16 grads down, bf16 weights up)
                                 + 28N / beta_cpu    (CPU Adam: read w,m,v (fp32) + g (bf16),
                                                      write w,m,v + bf16 copy)
N = 7e9, F = 150e12 FLOP/s achieved, beta_pcie = 25e9 B/s, beta_cpu = 200e9 B/s.
The crossover T* = F (4/beta_pcie + 28/beta_cpu) / 6 does not depend on N.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
N, F, bp, bc = 7e9, 150e12, 25e9, 200e9
t_pcie, t_cpu = 4 * N / bp, 28 * N / bc
t_off = t_pcie + t_cpu
Tstar = F * (4 / bp + 28 / bc) / 6
T = np.logspace(np.log10(512), np.log10(2e6), 300)
tc = 6 * N * T / F

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                             gridspec_kw=dict(wspace=0.36))
a1.loglog(T, tc, color=lm.ACCENT)
a1.loglog(T, np.full_like(T, t_off), color=lm.CORAL)
a1.loglog(T, np.full_like(T, t_pcie), color=lm.CORAL, lw=0.8, ls=(0, (3, 2)), alpha=0.8)
a1.axvline(Tstar, color="#888888", lw=0.6, ls=":")
a1.text(Tstar * 1.15, 0.06, f"$T^\\star \\approx {Tstar:.0f}$", fontsize=7.8, color="#555555")
a1.text(2.6e4, t_off * 1.25, f"offload overhead ({t_off:.1f} s)", color=lm.CORAL, fontsize=7.8)
a1.text(1.9e6, t_pcie / 1.3, "PCIe part", color=lm.CORAL, fontsize=7.2, ha="right", va="top")
a1.text(2.2e5, 6 * N * 2.2e5 / F / 2.2, "GPU compute", color=lm.ACCENT, fontsize=7.8,
        ha="left", va="top")
a1.set_xlim(512, 2e6); a1.set_ylim(0.04, 150)
a1.set_xticks([1e3, 1e4, 1e5, 1e6]); a1.set_xticklabels(["1k", "10k", "100k", "1M"])
a1.set_yticks([0.1, 1, 10, 100]); a1.set_yticklabels(["0.1 s", "1 s", "10 s", "100 s"])
a1.minorticks_off()
a1.set_xlabel("tokens per optimizer step $T$")
a1.set_ylabel("time per optimizer step")
a1.set_title("(a) two clocks", loc="left", fontsize=8.5)

frac = t_off / (tc + t_off)
a2.semilogx(T, 100 * frac, color=lm.CORAL)
for Tm, lab in [(2048, "one sequence\nof 2048 tokens"), (65536, "32 sequences"), (1048576, "512 sequences")]:
    f = t_off / (6 * N * Tm / F + t_off)
    a2.plot([Tm], [100 * f], "o", color=lm.CORAL, ms=4)
    pct = f"{100*f:.0f}%" if f > 0.02 else f"{100*f:.1f}%"
    a2.text(Tm * 1.25, 100 * f + 3, f"{lab}: {pct}", fontsize=7.3, color=lm.INK,
            va="bottom", ha="left" if Tm < 5e5 else "center")
a2.set_xlim(512, 2e6); a2.set_ylim(0, 100)
a2.set_xticks([1e3, 1e4, 1e5, 1e6]); a2.set_xticklabels(["1k", "10k", "100k", "1M"])
a2.minorticks_off()
a2.set_xlabel("tokens per optimizer step $T$")
a2.set_ylabel("share of time on offloading (%)")
a2.set_title("(b) the overhead, amortised", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_offload")
print(t_pcie, t_cpu, t_off, Tstar)
for Tm in [2048, 65536, 1048576]:
    print(Tm, t_off / (6 * N * Tm / F + t_off), 6*N*Tm/F)
