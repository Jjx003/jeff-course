"""Chapter 7: why selectivity matters in a state-space recurrence.

A one-number state reads a stream of tokens. Each token carries a value v_t
(random distractors, drawn N(0,1)) and a flag u_t in {0,1} marking the few
tokens that matter (two marked tokens, with values +1.0 and -0.6).
Task: at every moment, report the value of the most recent marked token.
  time-invariant:  h_t = a h_{t-1} + (1 - a) v_t, for a = 0.9 and a = 0.99,
                   the same decay for every token (the flag cannot gate).
  selective:       Delta_t = softplus(12 u_t - 7), abar_t = exp(-Delta_t),
                   h_t = abar_t h_{t-1} + (1 - abar_t) v_t
                   (zero-order-hold discretisation with A = -1, as in Mamba),
                   so the input itself sets how much to keep.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(7)
T = 140
v = rng.normal(size=T)
u = np.zeros(T)
marks = {12: 1.0, 80: -0.6}
for t, val in marks.items():
    v[t] = val; u[t] = 1
target = np.full(T, np.nan)
cur = np.nan
for t in range(T):
    if u[t]: cur = v[t]
    target[t] = cur


def lti(a):
    h = np.zeros(T); s = 0.0
    for t in range(T):
        s = a * s + (1 - a) * v[t]; h[t] = s
    return h


soft = lambda z: np.log1p(np.exp(z))
delta = soft(12 * u - 7)
abar = np.exp(-delta)
print("abar unmarked", abar[0], "abar marked", abar[12])
hs = np.zeros(T); s = 0.0
for t in range(T):
    s = abar[t] * s + (1 - abar[t]) * v[t]; hs[t] = s
for name, h in [("a=0.9", lti(0.9)), ("a=0.99", lti(0.99)), ("selective", hs)]:
    ok = ~np.isnan(target)
    print(name, "RMS error", np.sqrt(np.mean((h[ok] - target[ok]) ** 2)))

fig, axs = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.3), sharex=True,
                        gridspec_kw=dict(height_ratios=[0.8, 1.6], hspace=0.32))
ax = axs[0]
tt = np.arange(T)
ax.vlines(tt[u == 0], 0, v[u == 0], color="#BBBBBB", lw=1.0)
ax.vlines(tt[u == 1], 0, v[u == 1], color=lm.GOLD, lw=2.2)
ax.scatter(tt[u == 1], v[u == 1], color=lm.GOLD, s=14, zorder=3)
ax.axhline(0, color="#999999", lw=0.5)
ax.set_ylabel("token value", labelpad=2)
ax.set_ylim(-2.8, 2.8)
ax.text(14, 1.6, "marked: +1.0", color="#8A6A10", fontsize=7.3)
ax.text(82, -2.3, "marked: $-$0.6", color="#8A6A10", fontsize=7.3)
ax.set_title("(a) the input stream: distractors (grey) and two marked tokens (gold)", fontsize=8.5, loc="left")

ax = axs[1]
ax.plot(tt, target, color=lm.INK, lw=5, alpha=0.13, solid_capstyle="butt")
ax.plot(tt, lti(0.9), color=lm.BLUE, lw=1.0)
ax.plot(tt, lti(0.99), color=lm.CORAL, lw=1.3)
ax.plot(tt, hs, color=A, lw=1.8)
ax.axhline(0, color="#999999", lw=0.5)
ax.set_ylim(-1.25, 1.35)
ax.set_xlim(0, T - 1)
ax.set_xlabel("position $t$", labelpad=1)
ax.set_ylabel("state $h_t$", labelpad=2)
ax.set_title("(b) what each recurrence remembers", fontsize=8.5, loc="left")
ax.text(36, 1.14, "selective: holds the marked value", color=A, fontsize=7.5)
ax.text(105, 0.55, "fixed $a=0.99$:\nbarely moves", color=lm.CORAL, fontsize=7.3)
lm.annotate(ax, "fixed $a=0.9$: jittery,\nforgets in ~10 steps", (30, lti(0.9)[30]), (24, -1.12),
            color=lm.BLUE)
ax.text(124, -0.75, "goal (grey band)", color="#777777", fontsize=7.2)
lm.save(fig, __file__, "ch07_selective")
