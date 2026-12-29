"""Chapter 9: autoscaling a fleet through a day of traffic (synthetic).

Demand: a diurnal sine (mean 20 requests/s, swing +-14) with noise and a
burst at 14:00 that doubles traffic for 40 minutes. Each replica serves
mu = 2 requests/s at its latency target. The autoscaler looks every minute
at the last 2 minutes of traffic, asks for ceil(lambda / (0.7 mu)) replicas,
waits for a cold start of D minutes before a new replica serves, and
removes replicas only after demand has stayed lower for 15 minutes.
Compared with a static fleet sized for the (pre-burst) daily peak.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(7)
MU, TGT = 2.0, 0.7
tmin = np.arange(24 * 60)
th = tmin / 60
lam = 20 + 14 * np.sin(2 * np.pi * (th - 9) / 24) + rng.normal(0, 1.2, tmin.size)
burst = (th >= 14) & (th < 14 + 40 / 60)
base = lam.copy()
lam[burst] *= 2
lam = np.maximum(lam, 1)


def run(D):
    ready = []  # times at which pending replicas become ready
    n = math.ceil(lam[0] / (TGT * MU))
    cap = np.zeros(tmin.size)
    want_low_since = None
    for i in range(tmin.size):
        ready_now = [r for r in ready if r <= i]
        n += len(ready_now)
        ready = [r for r in ready if r > i]
        obs = lam[max(0, i - 2):i + 1].mean()
        want = math.ceil(obs / (TGT * MU))
        pending = len(ready)
        if want > n + pending:
            ready += [i + D] * (want - n - pending)
            want_low_since = None
        elif want < n:
            if want_low_since is None:
                want_low_since = i
            elif i - want_low_since >= 15:
                n = max(want, 1)
                want_low_since = None
        else:
            want_low_since = None
        cap[i] = n * MU
    return cap


peak = base.max()
static_n = math.ceil(peak / (TGT * MU))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                               gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.25))
cap3 = run(3)
cap10 = run(10)
for ax in (ax1, ax2):
    ax.plot(th, lam, color=lm.GRAY, lw=0.8)
    ax.axhline(static_n * MU, color=lm.PURPLE, lw=1.0, ls="--")
    ax.step(th, cap3, where="post", color=lm.ACCENT, lw=1.3)
ax2.step(th, cap10, where="post", color=lm.CORAL, lw=1.1)
short3 = lam > cap3
short10 = lam > cap10
ax2.fill_between(th, cap10, lam, where=short10, step="post", color=lm.CORAL, alpha=0.25, lw=0)
ax2.fill_between(th, cap3, lam, where=short3, step="post", color=lm.ACCENT, alpha=0.35, lw=0)
ax1.set_xlim(0, 24)
ax1.set_xticks([0, 6, 12, 18, 24])
ax1.set_xlabel("hour of day")
ax1.set_ylabel("requests per second")
ax1.text(0.4, static_n * MU + 1.5, f"static fleet: {static_n} replicas",
         color=lm.PURPLE, fontsize=7.5)
lm.annotate(ax1, "demand", xy=(20.5, lam[int(20.5 * 60)] - 1), xytext=(20.2, 1.5), color=lm.GRAY)
lm.annotate(ax1, "autoscaled capacity", xy=(9.5, cap3[int(9.5 * 60)]), xytext=(0.6, 38), color=lm.ACCENT)
ax1.set_ylim(0, 115)
ax1.set_title("(a) a day of traffic", loc="left", fontsize=8.5)
ax2.set_xlim(13.75, 15.25)
ax2.set_ylim(0, 115)
ax2.set_xticks([14, 14.5, 15])
ax2.set_xticklabels(["14:00", "14:30", "15:00"])
ax2.set_title("(b) the burst, up close", loc="left", fontsize=8.5)
ax2.text(14.55, 18, "cold start 3 min", color=lm.ACCENT, fontsize=7.5)
ax2.text(14.55, 9, "cold start 10 min", color=lm.CORAL, fontsize=7.5)
lm.save(fig, __file__, "ch09_autoscale")

gpuh_static = static_n * 24
gpuh3 = (cap3 / MU).sum() / 60
gpuh10 = (cap10 / MU).sum() / 60
print("peak", peak, "static_n", static_n, "GPUh static", gpuh_static, "auto3", gpuh3, "auto10", gpuh10)
print("mean util static", lam.sum() / 60 / MU / gpuh_static, "auto3", lam.sum() / 60 / MU / gpuh3)
print("short minutes: static", (lam > static_n * MU).sum(), "D=3", short3.sum(), "D=10", short10.sum())
print("burst peak", lam[burst].max(), "mean lam", lam.mean())
