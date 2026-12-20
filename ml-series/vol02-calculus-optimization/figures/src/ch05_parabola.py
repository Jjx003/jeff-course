"""Chapter 5, Section 2: gradient descent on a parabola -- the five regimes and the rate curve."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import lm, C_GD, arrow, frame

# ---------------- five regimes ----------------
cases = [(0.4, "(a) $\\eta\\lambda = 0.4$", "creeps in"),
         (1.0, "(b) $\\eta\\lambda = 1$", "one jump"),
         (1.6, "(c) $\\eta\\lambda = 1.6$", "overshoots, settles"),
         (2.0, "(d) $\\eta\\lambda = 2$", "bounces forever"),
         (2.15, "(e) $\\eta\\lambda = 2.15$", "blows up")]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
w = 0.2
lam = 1.0
for i, (el, title, tag) in enumerate(cases):
    xs = [1.0]
    for _ in range(12):
        xs.append((1 - el)*xs[-1])
    xs = np.array(xs)
    ax = fig.add_axes([i*w + 0.01, 0.47, w - 0.03, 0.42])
    xx = np.linspace(-1.6, 1.6, 200)
    ax.plot(xx, 0.5*lam*xx**2, color=lm.ACCENT, lw=1.2, alpha=0.8)
    n = 4 if el < 0.5 else 6
    for k in range(n):
        a = (xs[k], 0.5*xs[k]**2); b = (xs[k+1], 0.5*xs[k+1]**2)
        if abs(a[0] - b[0]) > 1e-9:
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(
                arrowstyle="-|>,head_length=0.35,head_width=0.18", color=C_GD, lw=0.9,
                connectionstyle="arc3,rad=-0.35" if b[0] < a[0] else "arc3,rad=0.35",
                shrinkA=1.5, shrinkB=1.5, alpha=max(0.35, 1 - 0.12*k)), zorder=5)
    ax.plot(xs[:n+1], 0.5*xs[:n+1]**2, "o", ms=2.6, color=C_GD, mew=0, zorder=6)
    ax.plot([xs[0]], [0.5], "o", ms=4, mfc="white", mec=lm.INK, mew=1.0, zorder=7)
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-0.12, 1.45)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.axhline(0, color="#CCCCCC", lw=0.5, zorder=0)
    fig.text(i*w + 0.005, 0.99, title, fontsize=8.5, va="top")
    fig.text(i*w + 0.005, 0.915, tag, fontsize=7.5, va="top", color=lm.GRAY, style="italic")
    # bottom: x_k against k
    ax2 = fig.add_axes([i*w + 0.025, 0.11, w - 0.045, 0.30])
    ks = np.arange(len(xs))
    ax2.axhline(0, color="#BBBBBB", lw=0.5)
    ax2.vlines(ks, 0, xs, color=C_GD, lw=1.0)
    ax2.plot(ks, xs, "o", ms=2.3, color=C_GD, mew=0)
    ax2.set_ylim(-2.4, 2.4); ax2.set_xlim(-0.6, 12.6)
    ax2.set_xticks([0, 6, 12]); ax2.set_yticks([-2, 0, 2] if i == 0 else [])
    if i == 0:
        ax2.set_ylabel("$x_k$", labelpad=0)
    ax2.set_xlabel("step $k$", labelpad=0)
    ax2.tick_params(labelsize=7)
    if i > 0:
        ax2.spines["left"].set_visible(False); ax2.tick_params(left=False)
lm.save(fig, __file__, "ch05_regimes")

# ---------------- margin: the V for one curvature ----------------
fig = plt.figure(figsize=(lm.WIDTHS["margin"], 1.45))
ax = fig.add_axes([0.2, 0.22, 0.77, 0.74])
el = np.linspace(0, 2.6, 400)
ax.axvspan(0, 1, color=lm.GREEN, alpha=0.07, lw=0)
ax.axvspan(1, 2, color=lm.GOLD, alpha=0.10, lw=0)
ax.axvspan(2, 2.6, color=lm.CORAL, alpha=0.08, lw=0)
ax.axhline(1, color="#AAAAAA", lw=0.6, ls=(0, (3, 3)))
ax.plot(el, np.abs(1 - el), color=lm.ACCENT, lw=1.6)
ax.set_xlim(0, 2.6); ax.set_ylim(0, 1.75)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1])
ax.tick_params(labelsize=7)
ax.set_xlabel(r"$\eta\lambda$", labelpad=0, fontsize=8)
ax.set_ylabel(r"$|1-\eta\lambda|$", labelpad=1, fontsize=8)
ax.text(0.5, 1.45, "creep", ha="center", fontsize=7, color=lm.GREEN)
ax.text(1.5, 1.45, "zig-zag", ha="center", fontsize=7, color=lm.WARN)
ax.text(2.3, 0.3, "di-\nverge", ha="center", fontsize=7, color=lm.CORAL)
lm.save(fig, __file__, "ch05_vee")

# ---------------- the rate curve for the line fit, predicted and measured ----------------
H = np.array([[7., 3.], [3., 2.]])
lams = np.linalg.eigvalsh(H)
fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.25))
ax = fig.add_axes([0.08, 0.17, 0.38, 0.70])
eta = np.linspace(0, 0.3, 600)
r1 = np.abs(1 - eta*lams[0]); r2 = np.abs(1 - eta*lams[1])
ax.plot(eta, r1, color=lm.BLUE, lw=1.0, alpha=0.8)
ax.plot(eta, r2, color=lm.CORAL, lw=1.0, alpha=0.8)
ax.plot(eta, np.maximum(r1, r2), color=lm.INK, lw=2.0, alpha=0.85)
ax.axhline(1, color="#AAAAAA", lw=0.6, ls=(0, (3, 3)))
es = 2/lams.sum(); rs = (lams[1]-lams[0])/(lams[1]+lams[0])
ax.plot([es], [rs], "o", ms=3.8, color=lm.INK, zorder=6)
ax.axvline(2/lams[1], ymax=0.17, color=lm.CORAL, lw=0.7, ls=(0, (2, 2)))
ax.set_xlim(0, 0.3); ax.set_ylim(0, 1.65)
ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.set_yticks([0, 0.5, 1, 1.5])
ax.set_xlabel(r"learning rate $\eta$", labelpad=1)
ax.set_ylabel(r"shrink factor per step", labelpad=1)
ax.text(0.119, 0.56, "steep\n$\\lambda = 8.41$", color=lm.CORAL, fontsize=7.5, ha="center")
ax.text(0.297, 0.55, r"gentle: $\lambda = 0.59$", color=lm.BLUE, fontsize=7.5, ha="right", va="top")
lm.annotate(ax, "best:\n$\\eta = 0.222$,\nfactor $0.868$", xy=(es, rs), xytext=(0.035, 1.22), color=lm.INK)
ax.text(2/lams[1] + 0.004, 0.2, "$2/\\lambda_{\\max}$", color=lm.CORAL, fontsize=7.5)
fig.text(0.0, 0.99, "(a) one V per eigenvalue", fontsize=8.5, va="top")

# (b) steps for a millionfold reduction: theorem versus actual runs from line A
def steps_from_A(et, tol=1e-6, kmax=6000):
    e = -np.array([1.6, 1.1]); e0 = np.linalg.norm(e)
    for k in range(1, kmax + 1):
        e = e - et*H @ e
        if np.linalg.norm(e) < tol*e0:
            return k
    return np.nan
ax = fig.add_axes([0.61, 0.17, 0.38, 0.70])
ec = 2/lams[1]
eg = np.linspace(0.01, ec - 1e-4, 800)
rho = np.maximum(np.abs(1 - eg*lams[0]), np.abs(1 - eg*lams[1]))
ax.axvspan(ec, 0.3, color=lm.CORAL, alpha=0.08, lw=0)
ax.semilogy(eg, np.log(1e6)/-np.log(rho), color=lm.INK, lw=1.4)
em = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 2/9, 0.23, 0.234, 0.236, 0.237])
sm = np.array([steps_from_A(e) for e in em])
ax.semilogy(em, sm, "o", ms=2.8, color=lm.GOLD, mec=lm.INK, mew=0.4, zorder=5)
ax.axvline(ec, color=lm.CORAL, lw=0.7, ls=(0, (2, 2)))
ax.set_xlim(0, 0.26); ax.set_ylim(40, 4000)
ax.set_xticks([0, 0.1, 0.2]); ax.set_yticks([100, 1000])
ax.set_yticklabels(["100", "1000"])
ax.set_xlabel(r"learning rate $\eta$", labelpad=1)
ax.set_ylabel(r"steps to shrink error $10^6\times$", labelpad=1, fontsize=8)
ax.text(0.2405, 900, "diverges", color=lm.CORAL, fontsize=7.5, rotation=90, va="center")
s_best = steps_from_A(2/9); s_23 = steps_from_A(0.23)
ax.annotate(f"{s_best}", xy=(2/9, s_best), xytext=(0.17, 60), fontsize=7.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=lm.GRAY))
ax.annotate(f"{s_23} at $\\eta = 0.23$", xy=(0.23, s_23), xytext=(0.085, 330), fontsize=7.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=lm.GRAY))
ax.text(0.03, 2500, "theorem", fontsize=7.5, color=lm.INK)
ax.text(0.03, 1700, "runs from line A", fontsize=7.5, color=lm.WARN)
fig.text(0.54, 0.99, "(b) the cost of each learning rate", fontsize=8.5, va="top")
print("steps at 2/9:", s_best, " at 0.23:", s_23, dict(zip(em.round(3), sm)))
lm.save(fig, __file__, "ch05_rate_curve")
