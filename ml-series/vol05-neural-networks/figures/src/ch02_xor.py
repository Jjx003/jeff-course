"""Chapter 2: XOR, solved by hand and by training.
 - ch02_xor_spaces:  hand-built step network. (a) input space with the two
   hidden units' lines; (b) the same four points in hidden space, where one
   line separates them.
 - ch02_xor_learned: a 2-2-1 network (tanh hidden, sigmoid output) trained by
   full-batch gradient descent on cross-entropy from different random starts.
   We report how many of 100 starts solve XOR. Gradients are computed by hand
   (that is Chapter 3's subject)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
Y = np.array([0, 1, 1, 0], float)
C0, C1 = lm.ACCENT, lm.CORAL


def points(ax, P, labels, s=55):
    for p, y in zip(P, labels):
        if y == 0:
            ax.scatter(*p, s=s, marker="o", facecolor="white", edgecolor=C0, lw=1.6, zorder=6)
        else:
            ax.scatter(*p, s=s, marker="o", color=C1, zorder=6)


def fig_spaces():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35))
    t = np.linspace(-0.6, 1.6, 10)
    # (a) input space
    a1.fill_between(t, 0.5 - t, 1.5 - t, color=C1, alpha=0.10, lw=0)
    a1.plot(t, 0.5 - t, color=lm.GREEN, lw=1.4)
    a1.plot(t, 1.5 - t, color=lm.PURPLE, lw=1.4)
    a1.text(0.97, -0.45, "$h_1$ line", color=lm.GREEN, fontsize=8, va="bottom")
    a1.text(1.38, 0.17, "$h_2$\nline", color=lm.PURPLE, fontsize=8, va="bottom", ha="center")
    a1.text(0.5, 0.5, "only $h_1$ on", color=C1, fontsize=7.5, ha="center", va="center", rotation=-45)
    points(a1, X, Y)
    for p in X:
        a1.annotate(f"({int(p[0])},{int(p[1])})", p, xytext=(5, -10), textcoords="offset points",
                    fontsize=7.5, color=lm.GRAY)
    a1.set_xlim(-0.5, 1.5); a1.set_ylim(-0.5, 1.5); a1.set_aspect("equal")
    a1.set_xlabel("$x_1$"); a1.set_ylabel("$x_2$", rotation=0, labelpad=6)
    a1.set_xticks([0, 1]); a1.set_yticks([0, 1])
    a1.set_title("(a) input space", fontsize=9)
    # (b) hidden space
    step = lambda z: (z >= 0).astype(float)
    H = np.stack([step(X.sum(1) - 0.5), step(X.sum(1) - 1.5)], 1)
    t2 = np.linspace(-0.5, 1.5, 10)
    a2.fill_between(t2, t2 - 0.5, -0.6, color=C1, alpha=0.10, lw=0)
    a2.plot(t2, t2 - 0.5, color=lm.INK, lw=1.2, ls="--")
    points(a2, H, Y)
    a2.annotate("$(0,1)$ and $(1,0)$\nboth land here", (1, 0), xytext=(0.52, -0.45),
                fontsize=7.5, color=lm.INK,
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7, shrinkB=6,
                                connectionstyle="arc3,rad=0.2"))
    a2.annotate("$(0,0)$", (0, 0), xytext=(5, -11), textcoords="offset points", fontsize=7.5, color=lm.GRAY)
    a2.annotate("$(1,1)$", (1, 1), xytext=(-12, 8), textcoords="offset points", fontsize=7.5, color=lm.GRAY)
    a2.text(0.30, 0.10, "output line", fontsize=7.5, rotation=45, rotation_mode="anchor", color=lm.INK)
    a2.set_xlim(-0.5, 1.5); a2.set_ylim(-0.5, 1.5); a2.set_aspect("equal")
    a2.set_xlabel("$h_1$"); a2.set_ylabel("$h_2$", rotation=0, labelpad=6)
    a2.set_xticks([0, 1]); a2.set_yticks([0, 1])
    a2.set_title("(b) hidden space", fontsize=9)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch02_xor_spaces")


def train(seed, steps=2000, lr=0.5, scale=1.0, width=2):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, scale, (width, 2)); b1 = np.zeros(width)
    w2 = rng.normal(0, scale, width); b2 = 0.0
    for _ in range(steps):
        A = X @ W1.T + b1; H = np.tanh(A)
        z = H @ w2 + b2; p = 1 / (1 + np.exp(-z))
        dz = (p - Y) / len(Y)                     # d(mean cross-entropy)/dz
        gw2 = H.T @ dz; gb2 = dz.sum()
        dA = np.outer(dz, w2) * (1 - H ** 2)
        gW1 = dA.T @ X; gb1 = dA.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; w2 -= lr * gw2; b2 -= lr * gb2
    loss = -np.mean(Y * np.log(p + 1e-12) + (1 - Y) * np.log(1 - p + 1e-12))
    return W1, b1, w2, b2, p, loss


def predict(params, P):
    W1, b1, w2, b2 = params[:4]
    return 1 / (1 + np.exp(-(np.tanh(P @ W1.T + b1) @ w2 + b2)))


def fig_learned():
    results = [train(s) for s in range(100)]
    solved = [s for s, r in enumerate(results) if np.all((r[4] > 0.5) == (Y == 1))]
    print(f"XOR solved from {len(solved)} of 100 random starts")
    failed = [s for s in range(100) if s not in solved]
    wide = [train(s, width=4) for s in range(100)]
    n4 = sum(np.all((r[4] > 0.5) == (Y == 1)) for r in wide)
    print(f"width 4: solved from {n4} of 100 random starts")
    show = [("w2", solved[0]), ("w2", solved[2]), ("w2", failed[0]), ("w4", 0)]
    g = np.linspace(-0.5, 1.5, 300)
    GX, GY = np.meshgrid(g, g)
    P = np.stack([GX.ravel(), GY.ravel()], 1)
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.85))
    cm = lm.cmap("diverging")
    for ax, (kind, s) in zip(axes, show):
        r = results[s] if kind == "w2" else wide[s]
        Z = predict(r, P).reshape(GX.shape)
        ax.contourf(GX, GY, Z, levels=np.linspace(0, 1, 21), cmap=cm, alpha=0.55)
        ax.contour(GX, GY, Z, levels=[0.5], colors=lm.INK, linewidths=1.1)
        W1, b1 = r[0], r[1]
        cols = [lm.GREEN, lm.PURPLE, lm.GOLD, lm.GRAY]
        for j in range(W1.shape[0]):   # hidden unit j's line: W1[j].x + b1[j] = 0
            col = cols[j]
            if abs(W1[j, 1]) > 1e-6:
                ax.plot(g, -(W1[j, 0] * g + b1[j]) / W1[j, 1], color=col, lw=1.0, ls=(0, (3, 2)))
        points(ax, X, Y, s=30)
        ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ok = np.all((r[4] > 0.5) == (Y == 1))
        lab = "2 hidden" if kind == "w2" else "4 hidden"
        ax.set_title(f"{lab}, start {s}: " + ("solved" if ok else "stuck"),
                     fontsize=8, color=lm.INK if ok else lm.WARN)
        print(kind, s, "loss", r[5])
    fig.tight_layout(w_pad=0.5)
    lm.save(fig, __file__, "ch02_xor_learned")


if __name__ == "__main__":
    fig_spaces()
    fig_learned()
