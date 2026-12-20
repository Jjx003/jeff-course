"""Ch05: one update, three representations.

A value estimate over a one-dimensional state s in [0, 1] (think of the
position of a cart) receives a single semi-gradient update at s* = 0.35
towards a target 0.6 above its current value. Step sizes are chosen so the
estimate at s* moves (to first order) halfway to the target in each panel.
(a) table with 20 cells, (b) linear model on 12 Gaussian bumps,
(c) small ReLU network (1-32-32-1), first fitted to the same starting curve.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")
import ch05_common as C

rng = np.random.default_rng(3)
s = np.linspace(0, 1, 400)
f0 = lambda x: 0.55 + 0.25 * np.sin(2 * np.pi * x * 1.1 + 0.4) + 0.1 * x
star, jump = 0.35, 0.6

# (a) table
nb = 20
cells = np.minimum((s * nb).astype(int), nb - 1)
tab = f0((np.arange(nb) + 0.5) / nb)
kstar = int(star * nb)
tab_after = tab.copy()
tab_after[kstar] += 0.5 * jump

# (b) linear on Gaussian bumps
cen = np.linspace(0, 1, 12)
wid = 0.07
phi = lambda x: np.exp(-0.5 * ((np.atleast_1d(x)[:, None] - cen) / wid) ** 2)
w = np.linalg.lstsq(phi(s), f0(s), rcond=None)[0]
ps = phi(star)[0]
target_lin = phi(star)[0] @ w + jump
alpha = 0.5 / (ps @ ps)
w_after = w + alpha * (target_lin - ps @ w) * ps

# (c) network, fitted to f0 first
net = C.MLP([1, 32, 32, 1], rng)
X = s[:, None]
for it in range(6000):
    idx = rng.integers(len(s), size=64)
    q = net.forward(X[idx], keep=True)
    net.adam(net.backward((q - f0(s[idx])[:, None]) / 64), lr=3e-3)
before_net = net.forward(X)[:, 0]
q = net.forward(np.array([[star]]), keep=True)
gr = net.backward(np.ones((1, 1)))
gn2 = sum((g ** 2).sum() for g in gr)
a_net = 0.5 / gn2
for p, g in zip(net.p, gr):
    p += a_net * jump * g
after_net = net.forward(X)[:, 0]
print("net fit rmse %.4f; change at s*: %.3f (aim 0.30); change at s=0.9: %.3f"
      % (np.sqrt(np.mean((before_net - f0(s)) ** 2)),
         after_net[np.argmin(abs(s - star))] - before_net[np.argmin(abs(s - star))],
         after_net[np.argmin(abs(s - 0.9))] - before_net[np.argmin(abs(s - 0.9))]))

panels = [("(a) table: 20 separate numbers", tab[cells], tab_after[cells]),
          ("(b) linear in 12 bump features", phi(s) @ w, phi(s) @ w_after),
          ("(c) small neural network", before_net, after_net)]
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05), sharey=True)
fig.subplots_adjust(wspace=0.08)
for ax, (title, b, a) in zip(axes, panels):
    ax.fill_between(s, b, a, color=lm.ACCENT, alpha=0.18, lw=0)
    ax.plot(s, b, color=lm.GRAY, lw=1.2)
    ax.plot(s, a, color=lm.ACCENT, lw=1.6)
    yb = np.interp(star, s, b)
    ax.plot([star], [yb + jump], "o", color=lm.CORAL, ms=4, zorder=5)
    ax.annotate("", xy=(star, yb + jump), xytext=(star, yb),
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.9, shrinkA=0, shrinkB=3))
    ax.text(star + 0.03, yb + jump + 0.02, "target", color=lm.CORAL, fontsize=7.5, va="bottom")
    ax.set_title(title, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.15, 1.45)
    ax.set_xlabel("state $s$")
    ax.set_xticks([0, star, 1]); ax.set_xticklabels(["0", "$s^*$", "1"])
axes[0].set_ylabel("estimated value")
axes[0].text(0.5, 0.2, "before", color=lm.GRAY, fontsize=7.5)
axes[0].text(0.44, 0.86, "after", color=lm.ACCENT, fontsize=7.5)
lm.save(fig, __file__, "ch05_generalise")
