"""Learning-rate schedules and what they do to a noisy training run (synthetic linear regression)."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, ptitle, make_regression

N, D, Bsz = 10_000, 20, 32
X, y = make_regression(N, D, noise=1.0, seed=2)
w_star = np.linalg.solve(X.T @ X, X.T @ y)
def loss(w): return np.mean((X @ w - y)**2)
L_star = loss(w_star)

steps_per_epoch = N // Bsz
E = 16
K = E*steps_per_epoch
eta0 = 0.1
warm = int(0.05*K)

def s_const(k): return eta0
def s_step(k): return eta0 * (0.1 if k >= K//2 else 1) * (0.1 if k >= 3*K//4 else 1)
def s_cos(k):
    if k < warm: return eta0*(k + 1)/warm
    return eta0*0.5*(1 + np.cos(np.pi*(k - warm)/(K - warm)))
def s_inv(k): return eta0/(1 + k/steps_per_epoch)

scheds = [("constant", s_const, lm.GRAY), ("step decay", s_step, lm.CORAL),
          ("$1/t$ decay", s_inv, lm.GREEN), ("warmup + cosine", s_cos, lm.PURPLE)]

def train(sched, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros(D); k = 0; rec_k, rec_l = [], []
    for ep in range(E):
        perm = rng.permutation(N)
        for s in range(steps_per_epoch):
            idx = perm[s*Bsz:(s+1)*Bsz]
            g = 2*X[idx].T @ (X[idx] @ w - y[idx])/Bsz
            w -= sched(k)*g; k += 1
            if k % 20 == 0:
                rec_k.append(k); rec_l.append(loss(w) - L_star)
    return np.array(rec_k), np.array(rec_l)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.4))
ax = fig.add_axes([0.06, 0.17, 0.33, 0.71])
kk = np.arange(K)
for name, f, c in scheds:
    ax.plot(kk/steps_per_epoch, [f(k) for k in kk], color=c, lw=1.4)
ax.text(10.5, 0.104, "constant", color=lm.GRAY, fontsize=7.5)
ax.text(8.3, 0.016, "step\ndecay", color=lm.CORAL, fontsize=7.5)
ax.text(1.6, 0.045, "$1/t$", color=lm.GREEN, fontsize=7.5)
ax.text(5.5, 0.083, "warmup + cosine", color=lm.PURPLE, fontsize=7.5)
ax.set_xlim(0, E); ax.set_ylim(0, 0.115)
ax.set_xlabel("epoch", labelpad=1); ax.set_ylabel("learning rate $\\eta_k$", labelpad=1)
ptitle(fig, 0.0, 0.99, "(a) four schedules")

ax = fig.add_axes([0.53, 0.17, 0.46, 0.71])
for name, f, c in scheds:
    res = [train(f, seed) for seed in range(8)]
    ks = res[0][0]; ls = np.mean([r[1] for r in res], 0)
    ax.semilogy(ks/steps_per_epoch, ls, color=c, lw=0.9 if name != "constant" else 0.7,
                alpha=1 if name != "constant" else 0.8)
    print(name, "final", ls[-20:].mean())
ax.set_xlim(0, E); ax.set_ylim(1e-5, 1)
ax.set_xlabel("epoch", labelpad=1); ax.set_ylabel(r"$\mathcal{L}(\mathbf{w}_k)-\mathcal{L}^\star$", labelpad=1)
ax.text(13.6, 3.5e-2, "constant", color=lm.GRAY, fontsize=7.5)
lm.annotate(ax, "each drop of $\\eta$ by $10\\times$\nlowers the floor by $10\\times$", (8.1, 5e-3), (0.6, 1.6e-4), color=lm.CORAL)
ax.text(15.9, 2.5e-3, "$1/t$", color=lm.GREEN, fontsize=7.5, ha="right")
ax.text(15.9, 1.3e-5, "cosine", color=lm.PURPLE, fontsize=7.5, ha="right")
ptitle(fig, 0.47, 0.99, "(b) SGD under each schedule (average of 8 runs)")
lm.save(fig, __file__, "ch07_schedules")
