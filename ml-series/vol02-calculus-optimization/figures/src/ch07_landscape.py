"""A real (small) neural network trained by minibatch SGD: noisy loss curve, a 1D slice, and a 2D slice of its landscape."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, ptitle, frame, TERRAIN, C_SGD, C_GD, C_MB

rng = np.random.default_rng(0)
# synthetic data: two interleaved spirals, labels +1 / -1
N = 400
tt = np.sqrt(rng.uniform(0, 1, N//2))*3*np.pi
P1 = np.stack([tt*np.cos(tt), tt*np.sin(tt)], 1)/(3*np.pi)
X = np.concatenate([P1, -P1]) + 0.03*rng.standard_normal((N, 2))
Y = np.concatenate([np.ones(N//2), -np.ones(N//2)])

H1 = H2 = 24
shapes = [(2, H1), (H1,), (H1, H2), (H2,), (H2, 1), (1,)]
sizes = [int(np.prod(s)) for s in shapes]
def unpack(th):
    out, i = [], 0
    for s, n in zip(shapes, sizes):
        out.append(th[i:i+n].reshape(s)); i += n
    return out
def forward(th, Xb):
    W1, b1, W2, b2, W3, b3 = unpack(th)
    h1 = np.tanh(Xb @ W1 + b1); h2 = np.tanh(h1 @ W2 + b2)
    return (h2 @ W3 + b3)[:, 0], (h1, h2)
def loss(th, Xb=X, Yb=Y):
    return np.mean((forward(th, Xb)[0] - Yb)**2)
def grad(th, Xb, Yb):
    W1, b1, W2, b2, W3, b3 = unpack(th)
    out, (h1, h2) = forward(th, Xb)
    d = 2*(out - Yb)[:, None]/len(Yb)
    gW3 = h2.T @ d; gb3 = d.sum(0)
    d2 = (d @ W3.T)*(1 - h2**2); gW2 = h1.T @ d2; gb2 = d2.sum(0)
    d1 = (d2 @ W2.T)*(1 - h1**2); gW1 = Xb.T @ d1; gb1 = d1.sum(0)
    return np.concatenate([g.ravel() for g in (gW1, gb1, gW2, gb2, gW3, gb3)])

D = sum(sizes)
th0 = np.concatenate([rng.standard_normal(n)*np.sqrt(1/s[0]) if len(s) == 2 else np.zeros(n)
                      for s, n in zip(shapes, sizes)])
# quick gradient check
e = np.zeros(D); e[5] = 1e-5
num = (loss(th0 + e) - loss(th0 - e))/2e-5
assert abs(num - grad(th0, X, Y)[5]) < 1e-6, (num, grad(th0, X, Y)[5])

B, ETA, K = 16, 0.1, 12000
th = th0.copy(); traj = [th.copy()]; mb_loss = []; full = []
for k in range(K):
    idx = rng.choice(N, B, replace=False)
    mb_loss.append(loss(th, X[idx], Y[idx]))
    eta = ETA if k < 0.75*K else ETA/10
    th = th - eta*grad(th, X[idx], Y[idx])
    if (k + 1) % 20 == 0:
        traj.append(th.copy()); full.append(loss(th))
traj = np.array(traj); thf = traj[-1]
acc = np.mean(np.sign(forward(thf, X)[0]) == Y)
print("D", D, "final loss", loss(thf), "accuracy", acc)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
# (a) loss curves
ax = fig.add_axes([0.055, 0.17, 0.27, 0.71])
ks = np.arange(1, K + 1)
ax.semilogy(ks, mb_loss, color=C_SGD, lw=0.25, alpha=0.35)
ax.semilogy(np.arange(20, K + 1, 20), full, color=C_GD, lw=1.2)
ax.axvline(0.75*K, color="#CCCCCC", lw=0.6, ls=(0, (2, 2)))
ax.text(0.75*K*1.03, 1.9, "$\\eta \\div 10$", fontsize=7.2, ha="left", color=lm.GRAY)
ax.text(600, 6e-3, "minibatch loss", color=C_SGD, fontsize=7.5)
ax.text(600, 1.9, "full training loss", color=C_GD, fontsize=7.5)
ax.set_xlim(0, K); ax.set_ylim(3e-3, 4)
ax.set_xticks([0, 4000, 8000, 12000]); ax.set_xticklabels(["0", "4k", "8k", "12k"])
ax.set_xlabel("step $k$", labelpad=1); ax.set_ylabel("loss", labelpad=1)
ptitle(fig, 0.0, 0.99, f"(a) training ({D} parameters)")

# (b) 1D slice from init to end
ax = fig.add_axes([0.39, 0.17, 0.22, 0.71])
al = np.linspace(-0.3, 1.3, 161)
ax.semilogy(al, [loss((1 - a)*th0 + a*thf) for a in al], color=lm.ACCENT, lw=1.4)
ax.plot([0, 1], [loss(th0), loss(thf)], "o", ms=4, mfc="white", mec=lm.INK, mew=1)
ax.text(0.02, loss(th0)*1.5, "start", fontsize=7.2)
ax.text(0.98, loss(thf)*0.45, "end", fontsize=7.2, ha="right", va="top")
ax.set_xlabel(r"$\alpha$ in $(1-\alpha)\theta_0 + \alpha\theta_K$", labelpad=1)
ax.set_xlim(-0.3, 1.3); ax.set_ylim(1e-3, 10)
ptitle(fig, 0.345, 0.99, "(b) a straight-line slice")

# (c) 2D slice spanned by the trajectory's top two principal directions
M = traj - thf
U, S, Vt = np.linalg.svd(M, full_matrices=False)
d1, d2 = Vt[0], Vt[1]
c1, c2 = M @ d1, M @ d2
print("variance explained", (S[:2]**2/np.sum(S**2)))
a1 = np.linspace(c1.min() - 0.15*np.ptp(c1), c1.max() + 0.15*np.ptp(c1), 70)
a2 = np.linspace(c2.min() - 0.3*np.ptp(c2), c2.max() + 0.3*np.ptp(c2), 70)
A1, A2 = np.meshgrid(a1, a2)
Z = np.array([[loss(thf + x*d1 + y*d2) for x in a1] for y in a2])
ax = fig.add_axes([0.665, 0.17, 0.33, 0.71])
lz = np.log10(Z)
ax.contourf(A1, A2, lz, levels=40, cmap=TERRAIN, alpha=0.85)
ax.contour(A1, A2, lz, levels=12, colors=lm.ACCENT, linewidths=0.4, alpha=0.5)
ax.plot(c1, c2, "-", color=C_SGD, lw=0.8)
ax.plot(c1[0], c2[0], "o", ms=4.2, mfc="white", mec=lm.INK, mew=1.1)
ax.scatter([0], [0], marker="*", s=55, color="white", edgecolor=lm.INK, linewidth=0.7, zorder=8)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("1st principal direction of the path", labelpad=2)
ax.set_ylabel("2nd direction", labelpad=2)
frame(ax)
ptitle(fig, 0.665, 0.99, "(c) the path, on a 2D slice")
lm.save(fig, __file__, "ch07_landscape")
