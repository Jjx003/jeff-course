"""Chapter 4: how often to checkpoint.
Young's (1974) first-order model: checkpoint every tau minutes of work,
each write costs delta minutes, failures arrive at random with mean time
between failures M. Wasted fraction w(tau) = delta / tau + tau / (2 M),
minimised at tau* = sqrt(2 delta M), where w* = sqrt(2 delta / M).
  ch04_young  (a) w(tau) for M = 3.1 h and three write times;
              (b) cluster MTBF M = m / n versus the number of accelerators n,
              for a per-accelerator MTBF m = 50,700 h. (Both numbers come from
              the Llama 3 report's 54-day snapshot: 419 unexpected
              interruptions on 16,384 GPUs, i.e. M = 1296 h / 419 = 3.1 h.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
M = 54 * 24 / 419 * 60          # minutes
m_gpu = 54 * 24 / 419 * 16384   # hours
print("M (h)", M / 60, "per-GPU MTBF (h)", m_gpu, "years", m_gpu / 8766)
tau = np.geomspace(1, 300, 400)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                              gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
for delta, col, lab, tl in [(10 / 60, lm.GREEN, "10 s", 1.3), (1.0, lm.BLUE, "1 min", 2.2),
                            (5.0, lm.CORAL, "5 min", 9.0)]:
    w = delta / tau + tau / (2 * M)
    ax.plot(tau, 100 * w, color=col, lw=1.6)
    ts = np.sqrt(2 * delta * M); ws = np.sqrt(2 * delta / M)
    ax.plot([ts], [100 * ws], "o", color=col, ms=4, zorder=5)
    ax.text(ts * 0.85, 100 * ws * {"5 min": 0.9, "1 min": 0.87}.get(lab, 0.8), f"best: {ts:.0f} min,\n{100 * ws:.1f}% wasted", color=col,
            fontsize=7, ha="right", va="top")
    if lab == "5 min":
        ax.text(tl, 100 * (delta / tl + tl / (2 * M)) * 1.35, f"write takes {lab}", color=col,
                fontsize=7.5, va="bottom", ha="left")
    elif lab == "1 min":
        ax.text(1.15, 34, f"write\ntakes {lab}", color=col, fontsize=7.5, va="top", ha="left")
    else:
        ax.text(1.12, 6.0, f"write\ntakes {lab}", color=col, fontsize=7.5, va="top", ha="left")
    print(lab, "tau*", ts, "waste*", ws)
ax.plot(tau, 100 * tau / (2 * M), color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(62, 12, "lost work\nalone", color=lm.GRAY, fontsize=7, ha="left", va="top")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 300); ax.set_ylim(1, 100)
ax.set_xticks([1, 3, 10, 30, 100, 300]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1%", "3%", "10%", "30%", "100%"])
ax.set_xlabel(r"checkpoint interval $\tau$ (minutes)", labelpad=1)
ax.set_ylabel("compute wasted", labelpad=1)
ax.set_title(r"(a) waste vs interval, $M = 3.1$ h", fontsize=8.5, loc="left")

n = np.geomspace(100, 1e6, 100)
ax2.plot(n, m_gpu / n, color=A, lw=1.8)
ax2.plot([16384], [m_gpu / 16384], "o", color=lm.CORAL, ms=4.5, zorder=5)
lm.annotate(ax2, "16,384 GPUs:\none failure every\n~3 hours", xy=(16384, m_gpu / 16384),
            xytext=(300, 0.09), color=lm.CORAL)
for yv, txt in [(24 * 7, "a week"), (24, "a day"), (1, "an hour")]:
    ax2.axhline(yv, color=lm.GRAY, lw=0.5, ls=":")
    ax2.text(1.1e6, yv, txt, color=lm.GRAY, fontsize=7, va="center", ha="left")
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(100, 1e6); ax2.set_ylim(0.03, 1000)
ax2.set_xlabel("number of accelerators $n$", labelpad=1)
ax2.set_ylabel("mean time between failures (h)", labelpad=1)
ax2.set_title("(b) bigger clusters fail more often", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_young")
