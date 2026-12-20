"""Chapter 2: networks as learned feature extractors.
 - ch02_folding: a 2-24-24-2-3 network (tanh hidden layers, then a linear
   2-unit bottleneck, softmax output) trained with Adam on three interleaved
   spirals (synthetic). The data AND a grid are pushed through to the 2-D
   bottleneck, where straight cuts separate the classes.
 - ch02_lift: disk-inside-a-ring (synthetic). (a) the best of ten width-2
   deep networks still misclassifies points; (b) three tanh hidden units lift
   the data into 3-D, where a plane separates it; (c) that plane pulled back
   to input space is a closed curve.
Training (lift): full-batch gradient descent with momentum on cross-entropy, with
hand-written gradients (backpropagation is Chapter 3). Seeded."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
C0, C1 = lm.ACCENT, lm.CORAL


# ---------------- a tiny MLP (tanh hidden layers, linear output logit) ----------------
def init(sizes, rng, scale=1.5):
    return [(rng.normal(0, scale / np.sqrt(m), (n, m)), np.zeros(n))
            for m, n in zip(sizes[:-1], sizes[1:])]


def forward(params, X, linear=()):
    """tanh on every hidden layer except those listed in `linear` (and the output)."""
    hs = [X]; h = X
    for i, (W, b) in enumerate(params):
        a = h @ W.T + b
        h = np.tanh(a) if (i < len(params) - 1 and i not in linear) else a
        hs.append(h)
    return hs


def loss_grad(params, X, y):
    hs = forward(params, X); z = hs[-1][:, 0]; p = 1 / (1 + np.exp(-z))
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    d = ((p - y) / len(y))[:, None]; grads = []
    for i in reversed(range(len(params))):
        W, b = params[i]; grads.append((d.T @ hs[i], d.sum(0)))
        if i > 0:
            d = (d @ W) * (1 - hs[i] ** 2)
    return loss, grads[::-1]


def train(params, X, y, steps=6000, lr=0.05, mom=0.9, wd=0.0):
    """wd: a small L2 penalty on weights keeps the tanh units out of saturation,
    so the intermediate pictures stay readable (Chapter 7 discusses weight decay)."""
    v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    for _ in range(steps):
        loss, g = loss_grad(params, X, y)
        for i in range(len(params)):
            gW = g[i][0] + wd * params[i][0]
            v[i] = (mom * v[i][0] + gW, mom * v[i][1] + g[i][1])
            params[i] = (params[i][0] - lr * v[i][0], params[i][1] - lr * v[i][1])
    return params, loss


def accuracy(params, X, y):
    return np.mean((forward(params, X)[-1][:, 0] > 0) == y)


# ---------------- data ----------------
def moons(n, rng, noise=0.08):
    t = rng.uniform(0, np.pi, n)
    a = np.stack([np.cos(t), np.sin(t)], 1)
    b = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
    X = np.concatenate([a, b]) + rng.normal(0, noise, (2 * n, 2))
    X = (X - X.mean(0)) / X.std(0)
    return X, np.r_[np.zeros(n), np.ones(n)]


def circles(n, rng):
    r1 = np.sqrt(rng.uniform(0, 0.45 ** 2, n)); t1 = rng.uniform(0, 2 * np.pi, n)
    r2 = rng.uniform(0.85, 1.25, n); t2 = rng.uniform(0, 2 * np.pi, n)
    X = np.concatenate([np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], 1),
                        np.stack([r2 * np.cos(t2), r2 * np.sin(t2)], 1)])
    return X, np.r_[np.ones(n), np.zeros(n)]


def scatter(ax, X, y, s=6, **kw):
    ax.scatter(*X[y == 0].T, s=s, color=C0, lw=0, alpha=0.85, **kw)
    ax.scatter(*X[y == 1].T, s=s, color=C1, lw=0, alpha=0.85, **kw)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------- multi-class version (softmax output), trained with Adam ----------------
def loss_grad_softmax(params, X, Y, linear=(2,)):
    hs = forward(params, X, linear); Z = hs[-1]; Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(len(Y)), Y] + 1e-12))
    d = P.copy(); d[np.arange(len(Y)), Y] -= 1; d /= len(Y); grads = []
    for i in reversed(range(len(params))):
        W, b = params[i]; grads.append((d.T @ hs[i], d.sum(0)))
        if i > 0:
            d = (d @ W) * (1 if (i - 1) in linear else (1 - hs[i] ** 2))
    return loss, grads[::-1]


def adam(params, X, Y, steps, lr=0.01, b1=0.9, b2=0.999, stop_loss=0.0):
    flat = [a for Wb in params for a in Wb]
    m = [np.zeros_like(a) for a in flat]; v = [np.zeros_like(a) for a in flat]
    for t in range(1, steps + 1):
        params = [(flat[2 * i], flat[2 * i + 1]) for i in range(len(flat) // 2)]
        loss, g = loss_grad_softmax(params, X, Y)
        if loss < stop_loss:          # stop early: keeps units out of saturation
            break
        gf = [a for Wb in g for a in Wb]
        for j in range(len(flat)):
            m[j] = b1 * m[j] + (1 - b1) * gf[j]; v[j] = b2 * v[j] + (1 - b2) * gf[j] ** 2
            flat[j] = flat[j] - lr * (m[j] / (1 - b1 ** t)) / (np.sqrt(v[j] / (1 - b2 ** t)) + 1e-8)
    return [(flat[2 * i], flat[2 * i + 1]) for i in range(len(flat) // 2)], loss


def spiral(n, K, rng, noise=0.12):
    X, Y = [], []
    for k in range(K):
        r = np.linspace(0.15, 1, n)
        t = 2 * np.pi * k / K + 1.5 * np.pi * r + rng.normal(0, noise, n)
        X.append(np.stack([r * np.cos(t), r * np.sin(t)], 1) * 2); Y.append(np.full(n, k))
    return np.concatenate(X), np.concatenate(Y)


CLS = [lm.ACCENT, lm.CORAL, lm.GREEN]
SOFT = ["#DCE0F0", "#FADBD2", "#D8EEDD"]


STOP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01


def fig_folding():
    X, Y = spiral(100, 3, np.random.default_rng(0))
    params, loss = adam(init([2, 24, 24, 2, 3], np.random.default_rng(0), scale=1.0), X, Y, 6000, stop_loss=STOP)
    acc = np.mean(forward(params, X, (2,))[-1].argmax(1) == Y)
    print(f"spiral net 2-24-24-2-3: loss {loss:.5f}, accuracy {acc:.3f}")
    feat = lambda P: forward(params, P, (2,))[3]    # the 2-D last hidden layer (linear)
    lim, n, m = 2.2, 15, 400
    ts = np.linspace(-lim, lim, m); vals = np.linspace(-lim, lim, n)
    lines = [(np.stack([ts, np.full(m, v)], 1), "#A9B3D9") for v in vals] + \
            [(np.stack([np.full(m, v), ts], 1), "#EDBFB2") for v in vals]
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25))
    # (a) input with grid
    ax = axes[0]
    for L, col in lines:
        ax.plot(L[:, 0], L[:, 1], color=col, lw=0.45, zorder=1)
    for k in range(3):
        ax.scatter(*X[Y == k].T, s=5, color=CLS[k], lw=0, zorder=3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); clean(ax)
    ax.set_title("(a) input space", fontsize=8.5)
    # (b) learned 2-D features, with the same grid carried along
    ax = axes[1]
    F = feat(X)
    W, b = params[-1]
    allQ = np.concatenate([F] + [feat(L) for L, _ in lines])
    lo, hi = allQ.min(0), allQ.max(0); pad = 0.04 * (hi - lo); lo, hi = lo - pad, hi + pad
    GX, GY = np.meshgrid(np.linspace(lo[0], hi[0], 400), np.linspace(lo[1], hi[1], 400))
    lab = (np.stack([GX.ravel(), GY.ravel()], 1) @ W.T + b).argmax(1).reshape(GX.shape)
    from matplotlib.colors import ListedColormap
    ax.contourf(GX, GY, lab, levels=[-0.5, 0.5, 1.5, 2.5], colors=SOFT, zorder=0)
    ax.contour(GX, GY, lab, levels=[0.5, 1.5], colors=lm.INK, linewidths=0.9, linestyles="--", zorder=4)
    for L, col in lines:
        Q = feat(L); ax.plot(Q[:, 0], Q[:, 1], color=col, lw=0.45, zorder=1)
    for k in range(3):
        ax.scatter(*F[Y == k].T, s=5, color=CLS[k], lw=0, zorder=3)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); clean(ax)
    ax.set_title("(b) learned features $\\mathbf{h}^{(3)}$", fontsize=8.5)
    # (c) pulled back
    ax = axes[2]
    g = np.linspace(-lim, lim, 400); GX, GY = np.meshgrid(g, g)
    lab = forward(params, np.stack([GX.ravel(), GY.ravel()], 1), (2,))[-1].argmax(1).reshape(GX.shape)
    ax.contourf(GX, GY, lab, levels=[-0.5, 0.5, 1.5, 2.5], colors=SOFT, zorder=0)
    ax.contour(GX, GY, lab, levels=[0.5, 1.5], colors=lm.INK, linewidths=0.9, linestyles="--", zorder=4)
    for k in range(3):
        ax.scatter(*X[Y == k].T, s=5, color=CLS[k], lw=0, zorder=3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); clean(ax)
    ax.set_title("(c) straight cuts, pulled back", fontsize=8.5)
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch02_folding")


def fig_lift():
    X, y = circles(120, np.random.default_rng(1))
    # (a) best of ten width-2 deep nets
    best = None
    for seed in range(10):
        p, l = train(init([2, 2, 2, 2, 1], np.random.default_rng(seed)), X, y, steps=6000)
        a = accuracy(p, X, y)
        if best is None or a > best[1]:
            best = (p, a, seed)
    p2, a2, s2 = best
    print(f"width-2 best of 10: accuracy {a2:.3f} (seed {s2})")
    p3, l3 = train(init([2, 3, 1], np.random.default_rng(0)), X, y, steps=6000, lr=0.1, wd=0.01)
    # tanh is odd, so negating a hidden unit's incoming AND outgoing weights leaves the
    # network's function unchanged. We flip units so the disk sits at the (+,+,+) corner,
    # purely for a clearer 3-D view.
    Hd = forward(p3, X)[1][y == 1].mean(0)
    sgn = np.sign(Hd)
    (W1_, b1_), (W2_, b2_) = p3
    p3 = [(W1_ * sgn[:, None], b1_ * sgn), (W2_ * sgn[None, :], b2_)]
    a3 = accuracy(p3, X, y)
    print(f"width-3: loss {l3:.4f}, accuracy {a3:.3f}")
    lim = 1.5
    g = np.linspace(-lim, lim, 300); GX, GY = np.meshgrid(g, g)
    G = np.stack([GX.ravel(), GY.ravel()], 1)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.2))
    axa = fig.add_axes([0.0, 0.06, 0.29, 0.8])
    axb = fig.add_axes([0.31, -0.06, 0.40, 1.04], projection="3d")
    axc = fig.add_axes([0.71, 0.06, 0.29, 0.8])
    for ax, p, title in [(axa, p2, f"(a) width 2, 3 layers: {100*a2:.0f}% right"),
                         (axc, p3, f"(c) width 3: {100*a3:.0f}% right")]:
        Z = forward(p, G)[-1][:, 0].reshape(GX.shape)
        ax.contourf(GX, GY, Z, levels=[-1e9, 0, 1e9], colors=["#E7EAF5", "#FBE3DC"])
        ax.contour(GX, GY, Z, levels=[0], colors=lm.INK, linewidths=1.1, linestyles="--")
        scatter(ax, X, y, s=5)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        clean(ax); ax.set_title(title, fontsize=8.5)
    # (b) hidden space of the width-3 net
    H = forward(p3, X)[1]
    axb.scatter(*H[y == 0].T, s=5, color=C0, depthshade=False, alpha=0.9)
    axb.scatter(*H[y == 1].T, s=5, color=C1, depthshade=False, alpha=0.9)
    # cube edges for orientation
    for a in (-1, 1):
        for c in (-1, 1):
            axb.plot([-1, 1], [a, a], [c, c], color="#CCCCCC", lw=0.5)
            axb.plot([a, a], [-1, 1], [c, c], color="#CCCCCC", lw=0.5)
            axb.plot([a, a], [c, c], [-1, 1], color="#CCCCCC", lw=0.5)
    W, b = p3[-1]
    w = W[0]
    k = int(np.argmax(np.abs(w)))
    others = [i for i in range(3) if i != k]
    u = np.linspace(-1, 1, 41); U, V = np.meshgrid(u, u)
    pts = np.zeros((3,) + U.shape); pts[others[0]] = U; pts[others[1]] = V
    pts[k] = -(b[0] + w[others[0]] * U + w[others[1]] * V) / w[k]
    pts[k][np.abs(pts[k]) > 1.0] = np.nan
    axb.plot_surface(*pts, color=lm.GOLD, alpha=0.35, linewidth=0, shade=False)
    axb.set_xlim(-1, 1); axb.set_ylim(-1, 1); axb.set_zlim(-1, 1)
    axb.set_xticks([]); axb.set_yticks([]); axb.set_zticks([])
    axb.set_axis_off()
    axb.view_init(elev=22, azim=35)
    axb.set_title("(b) the 3 hidden units' view", fontsize=8.5, y=1.0)
    lm.save(fig, __file__, "ch02_lift")


if __name__ == "__main__":
    fig_folding()
    fig_lift()
