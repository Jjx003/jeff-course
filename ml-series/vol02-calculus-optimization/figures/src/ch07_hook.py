"""Chapter 7 opening: on a 10,000-example regression, SGD is nearly done before GD takes one step."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, C_GD, C_SGD, C_MB, make_regression

N, D = 10_000, 20
X, y = make_regression(N, D)
H = 2*X.T @ X / N
w_star = np.linalg.solve(X.T @ X, X.T @ y)
def loss(w): return np.mean((X @ w - y)**2)
L_star = loss(w_star)
L = np.linalg.eigvalsh(H).max()
w0 = np.zeros(D)

# full-batch GD with eta = 1/L: one step per pass through the data
gd_x, gd_y = [0], [loss(w0) - L_star]
w = w0.copy()
for k in range(1, 31):
    w -= (1/L) * 2*X.T @ (X @ w - y)/N
    gd_x.append(k*N); gd_y.append(loss(w) - L_star)

rng = np.random.default_rng(1)
def sgd(B, eta, epochs, rec_every):
    w = w0.copy(); xs, ys = [0], [loss(w0) - L_star]; seen = 0
    for ep in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, B):
            idx = perm[s:s+B]
            g = 2*X[idx].T @ (X[idx] @ w - y[idx])/len(idx)
            w -= eta*g; seen += len(idx)
            if (seen // B) % rec_every == 0 or seen < 50*B:
                xs.append(seen); ys.append(loss(w) - L_star)
    return np.array(xs), np.array(ys)

s1x, s1y = sgd(1, 0.01, 30, 25)
s64x, s64y = sgd(64, 0.1, 30, 2)

fig, ax = lm.figure("text", aspect=0.56)
ax.loglog(s1x[1:], s1y[1:], color=C_SGD, lw=1.0, alpha=0.9)
ax.loglog(s64x[1:], s64y[1:], color=C_MB, lw=1.2)
ax.loglog(gd_x[1:], gd_y[1:], "o-", color=C_GD, ms=3.2, lw=1.4, mfc="white", mew=1.0)
ax.axhline(gd_y[0], color="#BBBBBB", lw=0.6, ls=(0, (3, 3)), zorder=0)
ax.text(1.3, gd_y[0]*1.3, "starting point", color=lm.GRAY, fontsize=7.5)
for e in [1, 10]:
    ax.axvline(e*N, color="#DDDDDD", lw=0.6, zorder=0)
ax.text(N*1.1, 1.6e-5, "1 pass", color=lm.GRAY, fontsize=7.5, va="bottom")
ax.text(10*N*1.1, 1.6e-5, "10 passes", color=lm.GRAY, fontsize=7.5, va="bottom")
ax.set_xlim(1, 3.2e5); ax.set_ylim(1e-5, 80)
ax.set_xlabel("examples processed (gradients of single examples computed)", labelpad=2)
ax.set_ylabel(r"$\mathcal{L}(\mathbf{w}) - \mathcal{L}^\star$", labelpad=2)
ax.text(1.5e4, 5.0, "full-batch gradient descent:\none step per pass", color=C_GD, fontsize=8.2, ha="left", va="center")
ax.text(2.0, 3e-3, "SGD, one example\nper step", color=C_SGD, fontsize=8.5, ha="left")
ax.text(1.2e3, 3.5e-4, "minibatches of 64", color=C_MB, fontsize=8.5, ha="left")
lm.save(fig, __file__, "ch07_hook")
print("L", L, "kappa", L/np.linalg.eigvalsh(H).min(), "GD after 1,10,30:", gd_y[1], gd_y[10], gd_y[30])
print("SGD1 at 1000 ex", s1y[np.searchsorted(s1x,1000)], "at N", s1y[np.searchsorted(s1x,N)], "end", s1y[-50:].mean())
print("SGD64 at N", s64y[np.searchsorted(s64x,N)], "end", s64y[-50:].mean())
