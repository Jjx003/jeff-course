"""Chapter 4: why low-precision weights need an fp32 master copy.

bf16 is emulated exactly in NumPy: a float32 is rounded to the nearest bf16
(round-to-nearest-even on the upper 16 bits), or stochastically rounded.
  ch04_swamp  (a) the representable numbers just below and above 1.0 in
              bf16 and fp16; (b) a normalisation gain that starts at 1.0 and
              receives a small, steady update every step: stored in bf16 it
              never moves, an fp32 master copy follows the updates, and bf16
              with stochastic rounding follows them on average.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT


def to_bf16(x):
    """Round float32 array to nearest bf16 (ties to even); returns float32."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def to_bf16_stochastic(x, rng):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    r = rng.integers(0, 1 << 16, size=u.shape, dtype=np.uint64)
    u = (u + r) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


# sanity checks of the emulation
assert to_bf16(np.float32(1 + 2**-7)) == np.float32(1 + 2**-7)
assert to_bf16(np.float32(1 + 2**-9)) == np.float32(1.0)
assert to_bf16(np.float32(1 - 0.001)) == np.float32(1.0)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                              gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.32))

# ---- (a) number grids near 1
lo, hi = 0.985, 1.025
def grid(mant):
    below = 1 - np.arange(0, 200) * 2.0**-(mant + 1)
    above = 1 + np.arange(0, 200) * 2.0**-mant
    g = np.concatenate([below, above])
    return g[(g >= lo) & (g <= hi)]
for y, mant, name, col in [(1.0, 7, "bf16", A), (0.0, 10, "fp16", lm.BLUE)]:
    g = grid(mant)
    ax.vlines(g, y - 0.28, y + 0.28, color=col, lw=0.9 if mant == 7 else 0.5)
    ax.text(lo - 0.0015, y, name, ha="right", va="center", color=col, fontsize=8.5)
ax.axhline(0.5, color="#dddddd", lw=0.5)
ax.annotate("", xy=(1.0, 1.42), xytext=(1 + 2**-7, 1.42),
            arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7, shrinkA=0, shrinkB=0))
ax.text(1 + 2**-8, 1.5, r"gap $2^{-7}\!\approx\!0.0078$", ha="left", va="bottom", fontsize=7.5)
ax.plot([0.999], [1.0], marker="v", color=lm.CORAL, ms=5, zorder=5)
ax.text(0.9975, 1.5, "0.999 rounds\nback to 1.0", color=lm.CORAL, fontsize=7, ha="right", va="center")
ax.set_xlim(lo, hi); ax.set_ylim(-0.5, 1.9)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks([0.99, 1.0, 1.01, 1.02])
ax.set_xlabel("value", labelpad=1)
ax.set_title("(a) the numbers near 1.0", fontsize=8.5, loc="left")

# ---- (b) a gain receiving steady small updates
steps = 600
upd = -5e-4                    # every step nudges the gain down by 0.0005
w32 = np.float32(1.0); wb = np.float32(1.0); ws = np.float32(1.0)
rng = np.random.default_rng(3)
P32, PB, PS = [w32], [wb], [ws]
for t in range(steps):
    w32 = np.float32(w32 + upd)
    wb = to_bf16(np.float32(wb + upd))
    ws = to_bf16_stochastic(np.float32(ws + upd), rng)
    P32.append(w32); PB.append(wb); PS.append(ws)
t = np.arange(steps + 1)
ax2.plot(t, PS, color=lm.GREEN, lw=1.0, drawstyle="steps-post")
ax2.plot(t, P32, color=lm.BLUE, lw=1.6)
ax2.plot(t, PB, color=lm.CORAL, lw=1.8)
ax2.text(330, 1.006, "stored in bf16: every update rounds away", color=lm.CORAL, fontsize=7.5,
         ha="center")
lm.annotate(ax2, "fp32 master copy", xy=(300, 0.85), xytext=(350, 0.93), color=lm.BLUE)
lm.annotate(ax2, "bf16 with stochastic\nrounding: right on average", xy=(200, PS[200]),
            xytext=(25, 0.70), color=lm.GREEN)
ax2.set_xlim(0, steps); ax2.set_ylim(0.66, 1.03)
ax2.set_xlabel("training step", labelpad=1)
ax2.set_ylabel("value of the gain", labelpad=1)
ax2.set_title(r"(b) 600 updates of $-0.0005$", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_swamp")
print("final fp32", P32[-1], "bf16", PB[-1], "stoch", PS[-1])
