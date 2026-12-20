"""Chapter 2: XOR, solved by training.
 - ch02_xor_hidden:  what a *learned* 2-2-1 network does to the plane.
   Small multiples of one run (random start 4) at several training steps:
   the unit square's grid and the four points mapped to hidden space
   h = tanh(W1 x + b1), with the output unit's line (dashed) and its two
   half-planes shaded.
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
    p = 1 / (1 + np.exp(-(np.tanh(X @ W1.T + b1) @ w2 + b2)))   # final predictions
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
    show = [("w2", 2), ("w2", 12), ("w2", failed[0]), ("w4", 0)]   # 12 is the run in ch02_xor_hidden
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


def fig_hidden(seed=12, snaps=(0, 50, 90, 2000)):
    """Small multiples: the hidden space of one 2-2-1 run as training proceeds."""
    lo, hi, n = 0.0, 1.0, 11
    ticks = np.linspace(lo, hi, n)
    tt = np.linspace(lo, hi, 200)
    fig, axes = plt.subplots(1, len(snaps), figsize=(lm.WIDTHS["wide"], 1.95))
    g = np.linspace(-1.12, 1.12, 200)
    G1, G2 = np.meshgrid(g, g)
    for k, (ax, st) in enumerate(zip(axes, snaps)):
        W1, b1, w2, b2, p, loss = train(seed, steps=st)
        f = lambda P: np.tanh(P @ W1.T + b1)
        out = w2[0] * G1 + w2[1] * G2 + b2
        ax.contourf(G1, G2, (out > 0).astype(float), levels=[-0.5, 0.5, 1.5],
                    colors=[lm.BLUE, lm.CORAL], alpha=0.14, zorder=0)
        ax.contour(G1, G2, out, levels=[0], colors=lm.INK, linewidths=1.0,
                   linestyles="--", zorder=2)
        for c in ticks:
            V = f(np.stack([np.full_like(tt, c), tt], 1))
            Hh = f(np.stack([tt, np.full_like(tt, c)], 1))
            ax.plot(V[:, 0], V[:, 1], color=lm.GOLD, lw=0.55, alpha=0.9, zorder=1)
            ax.plot(Hh[:, 0], Hh[:, 1], color=lm.PURPLE, lw=0.55, alpha=0.7, zorder=1)
        Hx = f(X)
        points(ax, Hx, Y, s=30)
        if k == 0 or st == snaps[-1]:
            cen = Hx.mean(0)
            merged = np.linalg.norm(Hx[1] - Hx[2]) < 0.1
            for i in range(4):
                if merged and i == 2:
                    continue
                q = Hx[i]
                lab = "$(0,1),(1,0)$" if (merged and i == 1) else f"$({int(X[i,0])},{int(X[i,1])})$"
                if k == 0:     # push labels away from the centre of the four points
                    d = q - cen
                    d = d / (np.linalg.norm(d) + 1e-9)
                    off, ha = (9 * d[0], 9 * d[1] - 3), ("left" if d[0] >= 0 else "right")
                else:          # final panel: keep labels inside the box
                    if merged and i == 1:
                        off, ha = (-6, -13), "center"
                    else:
                        off, ha = ((4, 6), "left") if q[0] < 0 else ((-6, 6), "right")
                ax.annotate(lab, q, xytext=off, textcoords="offset points",
                            fontsize=7, color=lm.INK, ha=ha, zorder=7,
                            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4))
        ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=7, length=2, pad=1.5)
        ax.set_xlabel("$h_1$", labelpad=0)
        if k == 0:
            ax.set_ylabel("$h_2$", rotation=0, labelpad=4)
        else:
            ax.set_yticklabels([])
        ax.set_title(f"step {st}, loss {loss:.2f}", fontsize=8.5)
        ax.set_aspect("equal")
        print(f"step {st}: loss {loss:.3f}, p={np.round(p, 2)}, H={np.round(Hx, 2).tolist()}")
    print("final weights", np.round(W1, 2).tolist(), np.round(b1, 2).tolist(),
          np.round(w2, 2).tolist(), round(b2, 2))
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch02_xor_hidden")


if __name__ == "__main__":
    fig_hidden()
    fig_learned()
