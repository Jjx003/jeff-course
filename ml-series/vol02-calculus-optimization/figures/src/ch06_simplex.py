"""Projection onto the probability simplex: geometry and the 'water level' rule."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, FEAS, arrow, label, white_halo


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.arange(1, len(v) + 1)
    rho = np.max(k[u - (css - 1) / k > 0])
    tau = (css[rho - 1] - 1) / rho
    return np.maximum(v - tau, 0), tau

# orthonormal coordinates on the plane x1+x2+x3 = 1
c0 = np.ones(3) / 3
e1 = np.array([1, -1, 0]) / np.sqrt(2)
e2 = np.array([1, 1, -2]) / np.sqrt(6)
to2 = lambda x: np.array([(x - c0) @ e1, (x - c0) @ e2])
to3 = lambda p: c0 + p[0] * e1 + p[1] * e2
V = [to2(np.eye(3)[i]) for i in range(3)]

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.45),
                         gridspec_kw=dict(width_ratios=[1.45, 1, 1], wspace=0.42))
ax = axes[0]
# region boundaries: lines through each vertex perpendicular to its two edges
L = 3.0
for i in range(3):
    for j in range(3):
        if i == j: continue
        d = V[j] - V[i]; nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        # outward normal of edge ij (pointing away from the third vertex)
        kk = 3 - i - j
        if (V[kk] - V[i]) @ nrm > 0: nrm = -nrm
        ax.plot(*np.c_[V[i], V[i] + L * nrm], color=lm.GRAY, lw=0.6, ls=":")
tri = np.array(V + [V[0]])
ax.fill(tri[:, 0], tri[:, 1], color=FEAS, ec=lm.GREEN, lw=1.4, zorder=2)
cen = sum(V) / 3
pts = [cen + np.array([0.0, -0.12])]
for k_ in range(3):                      # corner regions
    d = V[k_] - cen; pts.append(V[k_] + 0.4 * d / np.linalg.norm(d))
for (i_, j_) in [(0, 1), (1, 2), (2, 0)]:  # edge regions
    m_ = (V[i_] + V[j_]) / 2; d = m_ - cen; pts.append(m_ + 0.42 * d / np.linalg.norm(d) + 0.12 * (V[j_] - V[i_]))
for p in pts:
    q, _ = project_simplex(to3(p))
    q2 = to2(q)
    inside = np.linalg.norm(q2 - p) < 1e-9
    ax.plot(*p, "o", ms=3.8, color=lm.ACCENT if not inside else lm.ACCENT, zorder=5)
    if not inside:
        arrow(ax, p, q2, lm.ACCENT, lw=1.0, hw=0.2, hl=0.4)
        ax.plot(*q2, "o", ms=3.2, color=lm.GOLD, mec="white", mew=0.5, zorder=6)
names = ["$(1,0,0)$", "$(0,1,0)$", "$(0,0,1)$"]
offs = [(0.12, 0.1), (-0.12, 0.1), (0.0, -0.15)]
has = ["left", "right", "center"]
for v, nm in zip(V, names):
    d = cen - v
    white_halo(label(ax, v + 0.3 * d / np.linalg.norm(d), nm, size=6.8))


ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.05, 0.95); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) the simplex, seen face-on", fontsize=8.5, loc="left")

v = np.array([1.4, 1.0, 0.75, 0.2, -0.2, -0.5])
x, tau = project_simplex(v)
print("tau", tau, "x", np.round(x, 4), x.sum())
bx = axes[1]
idx = np.arange(1, 7)
bx.bar(idx, v, width=0.65, color="#DDD6E6")
top = np.maximum(v - tau, 0)
bx.bar(idx, top, bottom=tau, width=0.65, color=lm.ACCENT)
bx.axhline(tau, color=lm.CORAL, lw=1.2, ls="--")
bx.axhline(0, color="#999999", lw=0.6)
white_halo(label(bx, (6.5, tau + 0.1), "water level\n" r"$\tau=%.2f$" % tau, color=lm.CORAL, size=7, ha="right", va="bottom"))
for i_, (vi, xi) in enumerate(zip(v, x)):
    if xi > 0:
        bx.text(i_ + 1, vi + 0.05, f"{xi:.2f}", ha="center", fontsize=7, color=lm.ACCENT)
bx.set_xticks(idx); bx.set_ylim(-0.65, 1.7)
bx.set_xlabel("entry $i$"); bx.set_ylabel("$v_i$")
bx.set_title(r"(b) keep what sticks out", fontsize=8.5, loc="left")

cx = axes[2]
sm = np.exp(v) / np.exp(v).sum()
cx.bar(idx - 0.18, x, width=0.36, color=lm.ACCENT, label="projection")
cx.bar(idx + 0.18, sm, width=0.36, color=lm.CORAL, alpha=0.8, label="softmax")
cx.set_xticks(idx); cx.set_ylim(0, 0.75)
cx.set_xlabel("entry $i$"); cx.set_ylabel("probability")
cx.text(3.3, 0.62, "projection\n(sparsemax)", color=lm.ACCENT, fontsize=7)
cx.text(3.3, 0.42, "softmax", color=lm.CORAL, fontsize=7)
cx.set_title("(c) two ways to a distribution", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_simplex")
