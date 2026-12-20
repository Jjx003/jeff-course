"""Chapter 4: a one-unit LSTM with hand-set weights, run on a "marked recall" stream.

Input at each step: x_t = (v_t, m_t), with v_t a random +-1 value and m_t = 1 on
"marked" steps (0 otherwise). The job: remember the value at the most recent
marked step. Hand-set weights (no training):
  input gate   i_t = sigmoid(16 m_t - 8)    open only on marked steps
  forget gate  f_t = sigmoid(8 - 16 m_t)    keep, except erase on marked steps
  candidate    g_t = tanh(2 v_t)            the value to store (+-0.964)
  output gate  o_t = sigmoid(4) = 0.982     always (nearly) open
  c_t = f_t c_{t-1} + i_t g_t,   h_t = o_t tanh(c_t)

  ch04_handwired.pdf   traces of inputs, gates, cell and hidden state.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402


def sig(a):
    return 1 / (1 + np.exp(-a))


T = 40
rng = np.random.default_rng(4)
v = rng.choice([-1.0, 1.0], T)
m = np.zeros(T)
marks = [6, 24]
m[marks] = 1
v[6], v[24] = 1.0, -1.0

i_, f_, g_, o_, c_, h_ = (np.zeros(T) for _ in range(6))
c = 0.0
for t in range(T):
    i_[t] = sig(16 * m[t] - 8)
    f_[t] = sig(8 - 16 * m[t])
    g_[t] = np.tanh(2 * v[t])
    o_[t] = sig(4.0)
    c = f_[t] * c + i_[t] * g_[t]
    c_[t] = c
    h_[t] = o_[t] * np.tanh(c)
print("c just after marks:", c_[6], c_[24], " c at end:", c_[-1], " h at end:", h_[-1])
print("c before second mark:", c_[23], " leak per step ~", sig(-8) * np.tanh(2))

t = np.arange(1, T + 1)
fig, axs = plt.subplots(4, 1, figsize=(lm.WIDTHS["wide"], 3.9), sharex=True,
                        gridspec_kw=dict(hspace=0.38, height_ratios=[1, 1, 1.15, 1.15]))
for ax in axs:
    for k in marks:
        ax.axvspan(k + 0.5, k + 1.5, color=lm.GOLD, alpha=0.18, lw=0)
    ax.tick_params(axis="y", labelsize=7)

# (a) inputs
ax = axs[0]
ax.vlines(t, 0, v, color=lm.GRAY, lw=1.6, alpha=0.7)
ax.vlines(t[marks], 0, v[marks], color=lm.CORAL, lw=2.6)
ax.axhline(0, color="#999999", lw=0.6)
ax.set_ylim(-1.5, 1.5)
ax.set_yticks([-1, 1])
ax.set_ylabel("$v_t$", rotation=0, labelpad=10, va="center")
ax.text(0.0, 1.22, "(a) input values; marked steps shaded (the value to remember in coral)",
        transform=ax.transAxes, fontsize=8)

# (b) gates
ax = axs[1]
ax.step(t, i_, where="mid", color=lm.ACCENT, lw=1.6)
ax.step(t, f_, where="mid", color=lm.BLUE, lw=1.6)
ax.set_ylim(-0.12, 1.12)
ax.set_yticks([0, 1])
ax.text(15, 0.76, "forget gate $f_t$ (keep)", color=lm.BLUE, fontsize=8)
ax.text(15, 0.17, "input gate $i_t$ (write)", color=lm.ACCENT, fontsize=8)
ax.text(0.0, 1.22, "(b) gates: write and erase only on marked steps",
        transform=ax.transAxes, fontsize=8)

# (c) cell
ax = axs[2]
ax.axhline(0, color="#999999", lw=0.6)
ax.plot(t, c_, "-o", color=lm.ACCENT, ms=2.4, lw=1.4)
ax.set_ylim(-1.25, 1.25)
ax.set_yticks([-1, 0, 1])
ax.set_ylabel("$c_t$", rotation=0, labelpad=10, va="center")
ax.text(0.0, 1.13, "(c) cell state: holds $+0.96$, then is overwritten with $-0.96$",
        transform=ax.transAxes, fontsize=8)
lm.annotate(ax, "write $+1$", xy=(7, c_[6]), xytext=(9.5, 0.35), color=lm.INK)
lm.annotate(ax, "erase and write $-1$", xy=(25, c_[24]), xytext=(27.5, -0.35), color=lm.INK)

# (d) hidden state
ax = axs[3]
ax.axhline(0, color="#999999", lw=0.6)
ax.plot(t, h_, "-o", color=lm.PURPLE, ms=2.4, lw=1.4)
ax.set_ylim(-1.0, 1.0)
ax.set_yticks([-0.5, 0, 0.5])
ax.set_ylabel("$h_t$", rotation=0, labelpad=10, va="center")
ax.text(0.0, 1.13, r"(d) hidden state $h_t = o_t\tanh(c_t)$: what the rest of the network sees",
        transform=ax.transAxes, fontsize=8)
ax.set_xlabel("time step $t$")
ax.set_xlim(0.3, T + 0.7)
lm.save(fig, __file__, "ch04_handwired")
