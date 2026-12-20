"""Chapter 3: compute-optimal training from a fitted loss surface.
All curves are computed from the parametric fit
    L(N, D) = E + A / N^alpha + B / D^beta
with the constants of Besiroglu et al. (2024), a re-fit of the data of
Hoffmann et al. (2022, "Chinchilla"):  E=1.82, A=482.01, B=2085.43,
alpha=0.3478, beta=0.3658.  Losses are nats/token on the Chinchilla
training distribution; they are not comparable with other models' losses.
Figures:
  ch03_isoflop   -- (a) IsoFLOP valleys, (b) optimal N and D vs compute
  ch03_contours  -- loss contours in the (N, D) plane with iso-compute lines,
                    the compute-optimal path and some well-known models
  ch03_tokens_per_param -- training tokens per parameter of famous models
  ch03_overtrain -- training + inference cost for a fixed target loss
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm

lm.setup(accent="4A235A")
A_ = lm.ACCENT
E, A, B, al, be = 1.82, 482.01, 2085.43, 0.3478, 0.3658


def L(N, D):
    return E + A * N ** -al + B * D ** -be


a_exp, b_exp = be / (al + be), al / (al + be)
G = (al * A / (be * B)) ** (1 / (al + be))


def opt(C):
    return G * (C / 6) ** a_exp, (C / 6) ** b_exp / G


def sci(x):
    e = int(np.floor(np.log10(x)))
    return f"$10^{{{e}}}$"

# (name, params, training tokens) -- published figures
MODELS = [("GPT-3", 175e9, 300e9), ("Gopher", 280e9, 300e9),
          ("Chinchilla", 70e9, 1.4e12), ("LLaMA-65B", 65.2e9, 1.4e12),
          ("LLaMA-7B", 6.7e9, 1.0e12), ("Llama 2 7B", 6.7e9, 2.0e12),
          ("Llama 3 8B", 8.0e9, 15e12)]

# ------------------------------------------------------------------ isoflop
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.45),
                              gridspec_kw=dict(wspace=0.45, width_ratios=[1.35, 1]))
Cs = [1e19, 1e20, 1e21, 1e22, 1e23]
cm = LinearSegmentedColormap.from_list("c", ["#C9B6D6", A_])
for i, C in enumerate(Cs):
    N = np.logspace(7, 12.5, 300)
    D = C / (6 * N)
    m = (D > 1e8)
    col = cm(i / (len(Cs) - 1))
    ax.semilogx(N[m], L(N[m], D[m]), color=col, lw=1.4)
    No, Do = opt(C)
    ax.plot([No], [L(No, Do)], "o", ms=3.6, color=lm.CORAL, zorder=5)
    Nr_ = N[m][N[m] > No]; Lr_ = L(Nr_, C / (6 * Nr_))
    if i < 3:
        xr = Nr_[np.argmin(np.abs(Lr_ - 3.45))]
        ax.text(xr * 1.25, 3.45, sci(C), ha="left", va="center", fontsize=7.2, color=col)
    else:
        xr = 2.2e12
        ax.text(xr, L(xr, C / (6 * xr)) + 0.06, sci(C), ha="right", va="bottom",
                fontsize=7.2, color=col)
Cl = np.logspace(19, 23, 30)
ax.semilogx([opt(C)[0] for C in Cl], [L(*opt(C)) for C in Cl], color=lm.CORAL,
            lw=0.8, ls=(0, (2, 2)), zorder=4)
ax.text(1.2e7, 3.72, "$\\leftarrow$ too small", fontsize=7, color=lm.GRAY)
ax.text(1.2e7, 2.0, "labels:\ncompute $C$\nin FLOPs", fontsize=7, color=lm.GRAY, va="bottom")
ax.text(4.5e11, 1.99, "too big $\\rightarrow$", fontsize=7, color=lm.GRAY)
ax.set_xlim(1e7, 4e12); ax.set_ylim(1.95, 3.85)
ax.set_xlabel("parameters $N$", labelpad=1)
ax.set_ylabel("final loss (nats/token)", labelpad=1)
ax.set_title("(a) IsoFLOP valleys", fontsize=8.5, loc="left")

Cg = np.logspace(18, 26, 50)
No, Do = opt(Cg)
ax2.loglog(Cg, No, color=A_, lw=1.7)
ax2.loglog(Cg, Do, color=lm.GREEN, lw=1.7)
ax2.text(1e22, 6e8, f"$N_{{\\mathrm{{opt}}}}\\propto C^{{{a_exp:.2f}}}$", color=A_, fontsize=8)
ax2.text(1e18, 2e11, f"$D_{{\\mathrm{{opt}}}}\\propto C^{{{b_exp:.2f}}}$", color=lm.GREEN, fontsize=8)
ax2.set_xlabel("compute $C$ (FLOPs)", labelpad=1)
ax2.set_ylabel("parameters / tokens", labelpad=1)
ax2.set_title("(b) the valley floors", fontsize=8.5, loc="left")
ax2.set_xticks([1e18, 1e20, 1e22, 1e24, 1e26])
Cch = 6 * 70e9 * 1.4e12
ax2.plot([Cch, Cch], [70e9, 1.4e12], "o", ms=3.4, mfc="white", mec=lm.INK, mew=0.8, zorder=5)
lm.annotate(ax2, "Chinchilla", xy=(Cch * 0.85, 70e9 * 0.9), xytext=(3e22, 4e9), color=lm.INK)
lm.save(fig, __file__, "ch03_isoflop")

# ------------------------------------------------------------------ contours
fig, ax = lm.figure("text", aspect=0.8)
n = np.logspace(8, 12.7, 400); d = np.logspace(9, 14, 400)
NN, DD = np.meshgrid(n, d)
LL = L(NN, DD)
levels = np.round(np.arange(1.9, 3.31, 0.1), 2)
cmap = LinearSegmentedColormap.from_list("l", ["#B7A4C6", "#E4DAEC", "#FCFBFD"])
cf = ax.contourf(NN, DD, LL, levels=np.concatenate([[1.8], levels, [6]]), cmap=cmap)
cs = ax.contour(NN, DD, LL, levels=levels, colors="white", linewidths=0.5)
lab_lv = [l for l in levels if l in (2.0, 2.2, 2.5, 3.0)]
# place each label near the right edge (or bottom, for 3.0), where the lines are far apart
lab_pos = []
for lv in lab_lv:
    if lv < 2.9:
        Nl = 2.2e12; lab_pos.append((Nl, (B / (lv - E - A * Nl ** -al)) ** (1 / be)))
    else:
        Dl = 1.4e9; lab_pos.append(((A / (lv - E - B * Dl ** -be)) ** (1 / al), Dl))
ax.clabel(cs, levels=lab_lv, fmt="%.1f", fontsize=7, inline_spacing=2, manual=lab_pos)
ax.set_xscale("log"); ax.set_yscale("log")
fig.canvas.draw()
for C in [1e20, 1e22, 1e24, 1e26]:
    ax.plot(n, C / (6 * n), color=lm.INK, lw=0.6, ls=(0, (3, 3)), alpha=0.7)
    x = np.sqrt(C / 6 / 0.2)          # label where D/N = 0.2 (lower right)
    x = min(x, 2.2e12)
    y = C / (6 * x)
    p1 = ax.transData.transform((x, y)); p2 = ax.transData.transform((x * 10, y / 10))
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    if 5e9 < y < 6e13 and C < 1e25:
        ax.text(x, y * 1.12, f"$C=${sci(C)} FLOPs", fontsize=7, color=lm.INK, rotation=ang,
                rotation_mode="anchor", va="bottom")
Cg = np.logspace(19, 27, 50)
No, Do = opt(Cg)
ax.plot(No, Do, color=lm.CORAL, lw=2.0)
ax.text(1.5e11, 1.3e13, "compute-optimal\npath", color=lm.CORAL, fontsize=7.5, ha="right")
for name, Np, Dt in MODELS:
    ax.plot([Np], [Dt], "o", ms=4, mfc="white", mec=lm.INK, mew=0.9, zorder=6)
    off = {"GPT-3": (0.8, 0.62), "Gopher": (1.25, 1.0), "Chinchilla": (0.8, 1.55),
           "LLaMA-65B": (1.3, 0.72), "LLaMA-7B": (0.78, 1.0), "Llama 2 7B": (0.78, 1.0),
           "Llama 3 8B": (0.78, 1.0)}[name]
    ha = "right" if name in ("GPT-3", "Chinchilla", "LLaMA-7B", "Llama 2 7B", "Llama 3 8B") else "left"
    ax.text(Np * off[0], Dt * off[1], name, fontsize=7, color=lm.INK, ha=ha, va="center")
ax.set_xlim(1e8, 5e12); ax.set_ylim(1e9, 1e14)
ax.set_xlabel("parameters $N$", labelpad=1)
ax.set_ylabel("training tokens $D$", labelpad=1)
cb = fig.colorbar(cf, ax=ax, fraction=0.04, pad=0.02, ticks=[2.0, 2.4, 2.8, 3.2])
cb.set_label("predicted loss", fontsize=7.5); cb.ax.tick_params(labelsize=7)
cb.outline.set_visible(False)
lm.save(fig, __file__, "ch03_contours")

# ------------------------------------------------------------------ tokens per param
fig, ax = lm.figure("text", aspect=0.42)
rows = [("GPT-3 (2020)", 175e9, 300e9), ("Gopher (2021)", 280e9, 300e9),
        ("Chinchilla (2022)", 70e9, 1.4e12), ("LLaMA-65B (2023)", 65.2e9, 1.4e12),
        ("LLaMA-7B (2023)", 6.7e9, 1.0e12), ("Llama 2 7B (2023)", 6.7e9, 2.0e12),
        ("Llama 3 8B (2024)", 8.0e9, 15e12)]
y = np.arange(len(rows))[::-1]
r = np.array([Dt / Np for _, Np, Dt in rows])
cols = [lm.GRAY, lm.GRAY, A_, A_, lm.CORAL, lm.CORAL, lm.CORAL]
ax.barh(y, r, color=cols, height=0.62, zorder=3)
ax.set_xscale("log")
for yi, ri in zip(y, r):
    ax.text(ri * 1.12, yi, f"{ri:,.0f}" if ri >= 10 else f"{ri:.1f}", va="center", fontsize=7.2)
ax.set_yticks(y); ax.set_yticklabels([n for n, _, _ in rows], fontsize=7.5)
ax.axvline(20, color=A_, lw=0.9, ls=(0, (3, 2)), zorder=4)
ax.text(23, 5.6, "about 20:\ncompute-optimal", color=A_, fontsize=7, va="center")
ax.set_xlim(0.7, 6000)
ax.set_xlabel("training tokens per parameter, $D/N$", labelpad=1)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
lm.save(fig, __file__, "ch03_tokens_per_param")
for nm, Np, Dt in rows:
    print(nm, Dt / Np, "C=%.3g" % (6 * Np * Dt), "L=%.3f" % L(Np, Dt))

# ------------------------------------------------------------------ overtrain
C_ref = 1e23
N_ref, D_ref = opt(C_ref)
target = L(N_ref, D_ref)


def D_needed(N):
    gap = target - E - A * N ** -al
    return np.where(gap > 0, (B / np.maximum(gap, 1e-12)) ** (1 / be), np.inf)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3),
                              gridspec_kw=dict(wspace=0.5, width_ratios=[1.3, 1]))
Nr = np.logspace(np.log10(N_ref) - 1.2, np.log10(N_ref) + 0.75, 400)
Dn = D_needed(Nr)
ok = np.isfinite(Dn)
train = 6 * Nr * Dn
Ts = [0, 1e12, 1e13, 1e14]
cm2 = LinearSegmentedColormap.from_list("t", ["#C9B6D6", A_])
for i, T in enumerate(Ts):
    tot = train + 2 * Nr * T
    col = cm2(i / (len(Ts) - 1)) if T > 0 else lm.GRAY
    ax.loglog(Nr[ok], tot[ok], color=col, lw=1.5)
    j = np.nanargmin(np.where(ok, tot, np.inf))
    ax.plot([Nr[j]], [tot[j]], "o", ms=3.6, color=lm.CORAL, zorder=5)
    lab = "train only" if T == 0 else f"+{T/1e12:.0f}T served"
    ax.text(Nr[ok][-1] * 1.1, tot[ok][-1], lab, fontsize=7.2, color=col, va="center")
ax.set_xlim(Nr[ok][0] * 0.8, Nr[-1] * 8)
ax.set_ylim(6e22, 6e25)
ax.set_xlabel("parameters $N$", labelpad=1)
ax.set_ylabel("lifetime FLOPs", labelpad=1)
ax.set_title("(a) total cost at fixed quality", fontsize=8.5, loc="left")
ax.text(7e9, 1.5e25, "dots: cheapest\nsize", color=lm.CORAL, fontsize=7)

Tg = np.logspace(10, 15, 80)
ratio = []
from scipy.optimize import minimize_scalar
N_min = (A / (target - E)) ** (1 / al)        # smallest model that can reach the target
for T in Tg:                                  # exact 1-D minimisation over log N
    f = lambda u: np.log(6 * np.exp(u) * D_needed(np.exp(u)) + 2 * np.exp(u) * T)
    r = minimize_scalar(f, bounds=(np.log(N_min) + 1e-6, np.log(N_ref) + 1.0),
                        method="bounded", options=dict(xatol=1e-9))
    Nb = np.exp(r.x); ratio.append(D_needed(Nb) / Nb)
ax2.loglog(Tg, ratio, color=A_, lw=1.7)
ax2.axhline(D_ref / N_ref, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax2.text(1.5e12, D_ref / N_ref * 1.18, "compute-optimal", color=lm.GRAY, fontsize=7)
ax2.set_xlabel("tokens served over lifetime", labelpad=1)
ax2.set_ylabel("best $D/N$", labelpad=1)
ax2.set_title("(b) serve more, train longer", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch03_overtrain")
print("ref", N_ref, D_ref, D_ref / N_ref, "target", target)
for T in Ts:
    tot = np.where(ok, train + 2 * Nr * T, np.inf); j = np.argmin(tot)
    print(T, "N*", Nr[j], "D/N", Dn[j] / Nr[j], "train", train[j], "tot", tot[j])
