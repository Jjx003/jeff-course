"""Chapter 7: RoPE beyond its training length.

All curves are computed from the RoPE definition (Vol. 7, Ch. 7) with the
LLaMA head size d_k = 128 and base b = 10,000, training length 2,048.
  ch07_wavelengths  wavelength 2*pi/theta_i of every rotation pair, for
                    bases 1e4 and 5e5, against training lengths.
  ch07_arcs         angles visited by three pairs: in training, when read
                    beyond training as-is, and under position interpolation.
  ch07_ropescale    per-pair stretch factor of PI, NTK-aware scaling and
                    YaRN for s = 4; and the short-range score profile
                    sum_i cos(Delta * theta_i') each produces.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
dk, base, Ltr = 128, 1e4, 2048
i = np.arange(dk // 2)
theta = base ** (-2 * i / dk)
lam = 2 * np.pi / theta

# ---------------------------------------------------------------- wavelengths
fig, ax = lm.figure("text", aspect=0.56)
lam5 = 2 * np.pi / (5e5 ** (-2 * i / dk))
slow = lam > Ltr
ax.axhspan(Ltr, 1e7, color=lm.CORAL, alpha=0.06, lw=0)
ax.scatter(i[~slow], lam[~slow], s=9, color=A, zorder=3, lw=0)
ax.scatter(i[slow], lam[slow], s=9, color=lm.CORAL, zorder=3, lw=0)
ax.plot(i, lam5, color=lm.GRAY, lw=1.0, ls="--", zorder=2)
ax.axhline(Ltr, color=lm.INK, lw=0.7, ls=":")
ax.text(1, Ltr * 1.25, "training length: 2,048 tokens", fontsize=7.5, color=lm.INK)
ax.set_yscale("log")
ax.set_xlim(-1, 64)
ax.set_ylim(3, 4e6)
ax.set_xlabel("rotation pair $i$ (fast $\\rightarrow$ slow)", labelpad=1)
ax.set_ylabel("wavelength $2\\pi/\\theta_i$ (tokens)", labelpad=2)
lm.annotate(ax, f"{slow.sum()} slow pairs never\nturn a full circle\nduring training",
            (52, lam[52]), (30, 2.0e5), color=lm.CORAL)
lm.annotate(ax, "pair 0: a full turn\nevery 6.3 tokens", (0.6, lam[0]), (14, 6.5), color=A)
ax.text(63, 1.3e5, "base $5\\times10^5$\n(LLaMA 3)", fontsize=7.3, color="#666666",
        ha="right", va="center")
ax.text(40.5, lam[40] / 3.2, "base $10^4$", fontsize=7.3, color=A, ha="left")
lm.save(fig, __file__, "ch07_wavelengths")

# ---------------------------------------------------------------- arcs
pairs = [0, 45, 63]
names = ["pair 0 (wavelength 6.3)", "pair 45 (wavelength 4,080)", "pair 63 (wavelength 54,410)"]
rows = ["(a) trained\npositions 0\u20132,047",
        "(b) extrapolated\npositions 0\u20138,191",
        "(c) interpolated\n0\u20138,191, squeezed"]
fig, axs = plt.subplots(3, 3, figsize=(lm.WIDTHS["wide"], 4.7),
                        gridspec_kw=dict(hspace=0.12, wspace=0.0))
tt = np.linspace(0, 2 * np.pi, 400)
for c, pi_ in enumerate(pairs):
    th = theta[pi_]
    for r in range(3):
        ax = axs[r, c]
        ax.plot(np.cos(tt), np.sin(tt), color="#DDDDDD", lw=0.8, zorder=1)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
        if r == 0:
            m = np.arange(Ltr); ang = m * th; col = [A] * len(m)
            ax.scatter(np.cos(ang), np.sin(ang), s=4, color=A, lw=0, zorder=3)
            step = th
        elif r == 1:
            m = np.arange(4 * Ltr); ang = m * th
            seen = (ang % (2 * np.pi)) <= min(Ltr * th, 2 * np.pi) + 1e-9
            if Ltr * th >= 2 * np.pi:
                seen[:] = True
            ax.scatter(np.cos(ang[seen]), np.sin(ang[seen]), s=4, color=A, lw=0, zorder=3)
            ax.scatter(np.cos(ang[~seen]), np.sin(ang[~seen]), s=4, color=lm.CORAL, lw=0, zorder=3)
            step = th
        else:
            m = np.arange(4 * Ltr); ang = m * th / 4
            ax.scatter(np.cos(ang), np.sin(ang), s=4, color=A, lw=0, zorder=3)
            step = th / 4
        # first few positions as numbered spokes (fast pair only)
        if c == 0:
            for k in range(4):
                a_ = k * step
                ax.plot([0, np.cos(a_)], [0, np.sin(a_)], color=lm.GOLD, lw=1.0, zorder=4)
                ax.scatter([np.cos(a_)], [np.sin(a_)], s=16, color=lm.GOLD, zorder=5, lw=0)
                ax.text(1.22 * np.cos(a_), 1.22 * np.sin(a_), str(k), fontsize=7.5,
                        ha="center", va="center", color="#8A6A10")
        else:
            ax.plot([0, 1], [0, 0], color="#BBBBBB", lw=0.6, zorder=2)
        if r == 0:
            ax.set_title(names[c], fontsize=8, pad=2)
        if c == 0:
            ax.text(-1.75, 0, rows[r], fontsize=8.2, ha="center", va="center",
                    rotation=90, transform=ax.transData)
        # caption-like note under each panel
        span = (Ltr if r == 0 else 4 * Ltr) * step
        deg = np.degrees(span)
        note = f"{span / (2 * np.pi):,.1f} turns" if deg >= 360 else f"{deg:.1f}$^\\circ$ swept"
        if r == 1 and c > 0:
            new = deg - np.degrees(Ltr * th) if deg < 360 else None
            if Ltr * th < 2 * np.pi:
                note += "; red: new angles"
        ax.text(0, -1.38, note, fontsize=7.2, ha="center", va="center", color="#555555")
lm.save(fig, __file__, "ch07_arcs")

# ---------------------------------------------------------------- scaling
s = 4
stretch_pi = np.full_like(theta, s)
stretch_ntk = s ** (2 * i / (dk - 2))
rr = Ltr / lam
alpha, beta = 1.0, 32.0
gam = np.clip((rr - alpha) / (beta - alpha), 0, 1)
stretch_yarn = 1 / ((1 - gam) / s + gam)
print("NTK base", base * s ** (dk / (dk - 2)))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(wspace=0.3))
ax = axs[0]
ax.plot(i, stretch_pi, color=lm.CORAL)
ax.plot(i, stretch_ntk, color=lm.BLUE)
ax.plot(i, stretch_yarn, color=lm.GREEN)
ax.text(2, 4.12, "position interpolation", color=lm.CORAL, fontsize=7.5, va="bottom")
ax.text(30, 1.55, "NTK-aware", color=lm.BLUE, fontsize=7.5, rotation=0)
ax.text(18.5, 1.12, "YaRN", color=lm.GREEN, fontsize=7.5)
ax.set_ylim(0.8, 4.6)
ax.set_xlim(0, 63)
ax.set_xlabel("rotation pair $i$ (fast $\\rightarrow$ slow)", labelpad=1)
ax.set_ylabel("stretch $\\theta_i/\\theta_i'$", labelpad=2)
ax.set_title("(a) how much each pair is slowed", fontsize=8.5, loc="left")

ax = axs[1]
D = np.linspace(0, 40, 801)
def prof(th):
    return np.cos(np.outer(D, th)).mean(1)
ax.plot(D, prof(theta), color=lm.INK, lw=2.4, alpha=0.35)
ax.plot(D, prof(theta / stretch_pi), color=lm.CORAL)
ax.plot(D, prof(theta / stretch_ntk), color=lm.BLUE, lw=1.3)
ax.plot(D, prof(theta / stretch_yarn), color=lm.GREEN, lw=1.2, ls="--")
ax.set_xlim(0, 40)
ax.set_xlabel("offset $m'-m$ between query and key (tokens)", labelpad=1)
ax.set_ylabel("score profile", labelpad=2)
ax.set_title("(b) the view at short range", fontsize=8.5, loc="left")
ax.set_ylim(0.3, 1.03)
ax.text(17, 0.85, "position interpolation:\nthe peak is 4$\\times$ wider", color=lm.CORAL, fontsize=7.5)
ax.text(13, 0.36, "original (grey), NTK-aware (blue) and\nYaRN (green, dashed) nearly coincide", color="#555555",
        fontsize=7.3)
lm.save(fig, __file__, "ch07_ropescale")
