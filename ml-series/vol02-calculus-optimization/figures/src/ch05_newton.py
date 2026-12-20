"""Chapter 5, Section 6: Newton's method -- parabola jumps in 1-D, digits doubling,
the attraction to saddles, and a Rosenbrock showdown of every method in the chapter."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from ch05_common import (lm, C_GD, C_HB, C_NAG, C_NEWTON, terrain, star, start, frame,
                         TERRAIN, gd, heavy_ball, nesterov)

# ---------------- 1-D: fit a parabola, jump to its bottom ----------------
f = lambda x: np.exp(x) - 2*x
fp = lambda x: np.exp(x) - 2
fpp = lambda x: np.exp(x)
xstar = np.log(2)
fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.3))
ax = fig.add_axes([0.07, 0.17, 0.43, 0.70])
xx = np.linspace(-0.45, 1.6, 300)
ax.plot(xx, f(xx), color=lm.ACCENT, lw=1.8, zorder=4)
xs = [0.0]
for _ in range(5):
    xs.append(xs[-1] - fp(xs[-1])/fpp(xs[-1]))
cols = [C_NEWTON, lm.WARN]
for k in range(2):
    a = xs[k]
    model = f(a) + fp(a)*(xx - a) + 0.5*fpp(a)*(xx - a)**2
    ax.plot(xx, model, color=cols[k], lw=1.1, ls=(0, (4, 2)), zorder=3)
    xn = xs[k + 1]; mn = f(a) + fp(a)*(xn - a) + 0.5*fpp(a)*(xn - a)**2
    ax.plot([a], [f(a)], "o", ms=4, color=cols[k], zorder=6)
    ax.plot([xn], [mn], "v", ms=4, color=cols[k], zorder=6)
    ax.plot([xn, xn], [mn, f(xn)], color=cols[k], lw=0.7, zorder=2)
ax.text(-0.42, 1.62, "model at $x_0=0$", color=C_NEWTON, fontsize=7.5)
ax.text(1.12, 0.17, "model at\n$x_1 = 1$", color=lm.WARN, fontsize=7.5, ha="left")
ax.text(1.38, 1.38, "$f$", color=lm.ACCENT, fontsize=9)
ax.annotate("$x_2$", xy=(xs[2], f(xs[2])), xytext=(xs[2] - 0.35, 1.0), fontsize=7.5,
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=lm.INK, shrinkB=2))
ax.set_xlim(-0.45, 1.6); ax.set_ylim(0.1, 1.9)
ax.set_xticks([0, 0.5, 1, 1.5]); ax.set_yticks([0.5, 1, 1.5])
ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$f(x) = e^x - 2x$", labelpad=1)
fig.text(0.0, 0.99, "(a) fit a parabola, jump to its bottom", fontsize=8.5, va="top")
ax = fig.add_axes([0.64, 0.17, 0.35, 0.70])
err_n = np.abs(np.array(xs) - xstar)
xg = [0.0]
for _ in range(14):
    xg.append(xg[-1] - 0.25*fp(xg[-1]))
err_g = np.abs(np.array(xg) - xstar)
kn = np.arange(len(err_n)); keep = err_n > 1e-15
ax.semilogy(np.arange(len(err_g)), err_g, "o-", color=C_GD, ms=2.5, lw=1.1)
ax.semilogy(kn[keep], err_n[keep], "o-", color=C_NEWTON, ms=3, lw=1.4)
for k in range(2, 6):
    ax.text(k - 0.3, err_n[k], f"{err_n[k]:.0e}".replace("e-0", "e-"), fontsize=6.8,
            color=lm.WARN, va="center", ha="right")
ax.set_xlim(0, 14); ax.set_ylim(1e-15, 3)
ax.set_yticks([1e-15, 1e-10, 1e-5, 1])
ax.set_xlabel("step $k$", labelpad=1); ax.set_ylabel(r"error $|x_k - x^\star|$", labelpad=1)
ax.text(8, 1e-1, "GD, $\\eta = 0.25$", color=C_GD, fontsize=7.5)
ax.text(5.6, 1e-10, "Newton", color=lm.WARN, fontsize=7.5)
fig.text(0.58, 0.99, "(b) digits double", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_newton_1d")

# ---------------- margin: Newton is drawn to a saddle ----------------
F = lambda x, y: 0.5*x**2 - 0.5*y**2 + 0.25*y**4
def G(p): return np.array([p[0], -p[1] + p[1]**3])
def Hs(p): return np.array([[1.0, 0.0], [0.0, -1 + 3*p[1]**2]])
fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.7))
s = np.linspace(-1.5, 1.5, 300); X, Y = np.meshgrid(s, s)
Z = F(X, Y)
terrain(ax, X, Y, Z, np.linspace(-0.25, 1.2, 12), fill_levels=np.linspace(-0.3, 1.5, 40), lw=0.4)
p0 = np.array([1.2, 0.25])
P = [p0.copy()]
p = p0.copy()
for _ in range(5):
    p = p - np.linalg.solve(Hs(p), G(p)); P.append(p.copy())
P = np.array(P)
Pg = gd(G, p0, 0.3, 40)
ax.plot(Pg[:, 0], Pg[:, 1], "o-", color=C_GD, ms=1.6, lw=0.8, mew=0)
ax.plot(P[:, 0], P[:, 1], "o-", color=C_NEWTON, ms=2.5, lw=1.1, mec=lm.WARN, mew=0.4)
start(ax, p0)
ax.plot([0], [0], "x", color=lm.INK, ms=4, mew=1.0)
for yy in (-1, 1):
    star(ax, (0, yy), s=30)
ax.text(1.42, -0.42, "Newton", color=lm.WARN, fontsize=7, ha="right")
ax.text(0.25, 1.22, "GD", color=C_GD, fontsize=7)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([]); frame(ax)
lm.save(fig, __file__, "ch05_saddle")

# ---------------- showdown on the Rosenbrock banana ----------------
fr = lambda x, y: (1 - x)**2 + 100*(y - x**2)**2
def gr(p):
    x, y = p; return np.array([-2*(1 - x) - 400*x*(y - x*x), 200*(y - x*x)])
def hr(p):
    x, y = p; return np.array([[2 - 400*(y - x*x) + 800*x*x, -400*x], [-400*x, 200.0]])
x0 = np.array([-1.2, 1.0])
K = 2000
eta, beta = 0.001, 0.9
runs = {"GD": (C_GD, gd(gr, x0, eta, K)),
        "heavy ball": (C_HB, heavy_ball(gr, x0, eta, beta, K)),
        "Nesterov": (C_NAG, nesterov(gr, x0, eta, beta, K))}
p = x0.copy(); PN = [p.copy()]
for _ in range(30):
    g = gr(p); d = -np.linalg.solve(hr(p), g); t = 1.0
    while fr(*(p + t*d)) > fr(*p) + 1e-4*t*(g @ d):
        t /= 2
    p = p + t*d; PN.append(p.copy())
PN = np.array(PN)
runs["Newton"] = (C_NEWTON, PN)
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.4))
s1 = np.linspace(-1.6, 1.6, 400); s2 = np.linspace(-0.6, 1.8, 300)
X, Y = np.meshgrid(s1, s2); Z = fr(X, Y)
levs = np.logspace(-1.5, 3, 14)
for i, names in enumerate([("GD", "Newton"), ("heavy ball", "Nesterov")]):
    ax = fig.add_axes([0.0 + i*0.31, 0.15, 0.29, 0.74])
    ax.contourf(X, Y, Z, levels=np.logspace(-2, 3.3, 50), norm=LogNorm(), cmap=TERRAIN, alpha=0.45)
    ax.contour(X, Y, Z, levels=np.logspace(-1, 3, 9), colors=lm.ACCENT, linewidths=0.4, alpha=0.45)
    for nm in names:
        col, P = runs[nm]
        if nm == "Newton":
            ax.plot(P[:, 0], P[:, 1], "--", color=lm.INK, lw=0.7, zorder=7)
            ax.plot(P[:, 0], P[:, 1], "o", color=col, ms=3.4, mec=lm.INK, mew=0.6, zorder=8)
        else:
            ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=1.5 if nm == "GD" else 1.1, zorder=6)
            if nm == "GD":
                ax.plot([P[-1, 0]], [P[-1, 1]], "o", ms=4.2, color=col, mec="white", mew=0.6, zorder=9)
    start(ax, x0); star(ax, (1, 1))
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-0.6, 1.8)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("$x$", labelpad=1)
    if i == 0:
        ax.set_ylabel("$y$", labelpad=1)
    frame(ax)
    fig.text(0.0 + i*0.31, 0.99, ["(a) GD and Newton", "(b) heavy ball and Nesterov"][i], fontsize=8.5, va="top")
    if i == 0:
        lm.annotate(ax, "GD after 2000 steps", xy=tuple(runs["GD"][1][-1]), xytext=(-0.62, -0.45), color=C_GD, zorder=9)
        ax.text(-0.25, 1.35, "Newton:\n21 steps", color=lm.WARN, fontsize=7, ha="center")
ax = fig.add_axes([0.70, 0.15, 0.29, 0.74])
for nm, (col, P) in runs.items():
    v = fr(P[:, 0], P[:, 1]); ks = np.arange(len(v)) + 1; keep = v > 1e-14
    ax.loglog(ks[keep], v[keep], color=col, lw=1.4 if nm != "Newton" else 1.6,
              marker="o" if nm == "Newton" else None, ms=2.5, mec=lm.INK if nm == "Newton" else None, mew=0.4)
ax.set_xlim(1, 2500); ax.set_ylim(1e-12, 100)
ax.set_yticks([1e-12, 1e-8, 1e-4, 1])
ax.set_xlabel("step $k$ (log scale)", labelpad=1); ax.set_ylabel("$f(\\theta_k)$", labelpad=1)
ax.text(300, 0.3, "GD", color=C_GD, fontsize=7.5)
ax.text(1.4, 1e-10, "Newton", color=lm.WARN, fontsize=7.5)
ax.text(150, 1e-7, "heavy ball,\nNesterov", color=C_HB, fontsize=7.5, ha="center")
fig.text(0.65, 0.99, "(c) loss against step", fontsize=8.5, va="top")
print("newton steps", len(PN), [fr(*q) for q in PN][:24])
for nm in ["GD", "heavy ball", "Nesterov"]:
    P = runs[nm][1]; v = fr(P[:, 0], P[:, 1]); print(nm, P[-1], v[-1], np.argmax(v < 1e-6))
lm.save(fig, __file__, "ch05_showdown")
