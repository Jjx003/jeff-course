"""Chapter 3: what repeated data is worth.
Uses the functional form of Muennighoff et al. (2023), 'Scaling
Data-Constrained Language Models': with U unique tokens seen for
R = epochs - 1 extra passes, the effective amount of data is
    D' = U + U * Rstar * (1 - exp(-R / Rstar)),
with fitted Rstar ~ 15.4.  (a) effective data vs epochs; (b) the value of
one more pass, dD'/dR / U = exp(-R/Rstar).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
Rs = 15.4
ep = np.linspace(1, 60, 400)
R = ep - 1
eff = 1 + Rs * (1 - np.exp(-R / Rs))
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.1),
                              gridspec_kw=dict(wspace=0.4))
ax.plot(ep, ep, color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
ax.text(31, 25.5, "if repeats were\nas good as new", color=lm.GRAY, fontsize=7, rotation=0)
ax.plot(ep, eff, color=A, lw=1.8)
ax.axhline(1 + Rs, color=A, lw=0.7, ls=":")
ax.text(32, 1 + Rs + 1.2, f"ceiling $1+R^*\\approx{1+Rs:.1f}$", color=A, fontsize=7)
for e in [4, 16]:
    v = 1 + Rs * (1 - np.exp(-(e - 1) / Rs))
    ax.plot([e], [v], "o", ms=3.4, color=lm.CORAL, zorder=5)
    ax.text(e + 2.5, v - 3.0, f"{e} epochs: worth {v:.1f}", color=lm.CORAL, fontsize=7)
ax.set_xlim(0, 60); ax.set_ylim(0, 32)
ax.set_xlabel("epochs over the unique data", labelpad=1)
ax.set_ylabel("effective data / unique data", labelpad=1)
ax.set_title("(a) diminishing returns", fontsize=8.5, loc="left")

ax2.plot(ep, np.exp(-R / Rs), color=A, lw=1.8)
for e in [2, 4, 16, 40]:
    v = np.exp(-(e - 1) / Rs)
    ax2.plot([e], [v], "o", ms=3.0, color=lm.CORAL, zorder=5)
    ax2.text(e + 1.5, v + 0.03, f"{100*v:.0f}%", color=lm.CORAL, fontsize=7)
ax2.set_xlim(0, 60); ax2.set_ylim(0, 1.08)
ax2.set_xlabel("epoch number", labelpad=1)
ax2.set_ylabel("worth of a repeated token", labelpad=1)
ax2.set_title("(b) value of one more pass", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch03_repeat")
for e in [2, 4, 16, 40]:
    print(e, 1 + Rs * (1 - np.exp(-(e - 1) / Rs)), np.exp(-(e - 1) / Rs))
