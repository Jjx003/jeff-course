"""Chapter 7: contrastive learning.

ch07_forces : the gradient of the contrastive (InfoNCE / NT-Xent) loss on the
              anchor's embedding: a pull toward its positive with strength
              (1 - p_pos)/tau and a push away from each negative k with
              strength p_k/tau, p = softmax of cosine similarities / tau.
              (a) tau = 0.5, (b) tau = 0.1, (c) relative push exp((s-1)/tau).
ch07_simclr_toy : a tiny SimCLR trained in NumPy on synthetic 1-D signals.
              Four kinds of signal (hidden classes) appear at random circular
              shifts; augmentations are random shifts, gain and noise. The
              encoder is an MLP 32-64-64 with a projection head 64-32-2, whose
              output is normalised onto the unit circle. No labels are used in
              training; we colour points by class only to look.
"""
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

lm.setup(accent="AF601A")


# ===================================================================== forces
def forces_panel(ax, tau, title):
    deg = np.radians
    anchor = np.array([0.0, 1.0])
    pos_ang = deg(30)
    neg_angs = deg(np.array([138, 185, 235, 285, 335]))
    zpos = np.array([np.cos(pos_ang), np.sin(pos_ang)])
    zneg = np.c_[np.cos(neg_angs), np.sin(neg_angs)]
    Z = np.vstack([zpos, zneg])
    s = Z @ anchor
    p = np.exp(s / tau); p /= p.sum()
    ax.add_patch(Circle((0, 0), 1, fc="none", ec="#BBBBBB", lw=0.8))
    for k in range(len(zneg)):
        ax.plot([anchor[0], zneg[k, 0]], [anchor[1], zneg[k, 1]], color=lm.CORAL,
                lw=0.5, alpha=0.15 + 0.6 * p[k + 1] / p[1:].max(), ls=(0, (2, 2)))
    ax.plot([anchor[0], zpos[0]], [anchor[1], zpos[1]], color=lm.GREEN, lw=0.5, alpha=0.6,
            ls=(0, (2, 2)))
    ax.plot(*zneg.T, "o", color=lm.GRAY, ms=4.5, zorder=3)
    ax.plot(*zpos, "o", color=lm.GREEN, ms=5.5, zorder=3)
    ax.plot(*anchor, "o", color=lm.ACCENT, ms=6.5, zorder=6)
    sc = 1.0
    # pull: toward the positive, length ~ (1 - p_pos)
    u = (zpos - anchor) / np.linalg.norm(zpos - anchor)
    ax.add_patch(FancyArrowPatch(anchor, anchor + sc * (1 - p[0]) * u,
                 arrowstyle="-|>", mutation_scale=8, color=lm.GREEN, lw=1.6, zorder=5,
                 shrinkA=0, shrinkB=0))
    # pushes: away from each negative, length ~ p_k
    for k in range(len(zneg)):
        d = anchor - zneg[k]; d /= np.linalg.norm(d)
        Lk = sc * p[k + 1]
        if Lk > 0.03:
            ax.add_patch(FancyArrowPatch(anchor, anchor + Lk * d, arrowstyle="-|>",
                         mutation_scale=8, color=lm.CORAL, lw=1.6, zorder=5,
                         shrinkA=0, shrinkB=0))
        off = 1.3 if k != 0 else 1.25
        ax.text(*(zneg[k] * off), f"{p[k + 1]:.2f}", ha="center", va="center", fontsize=6.8,
                color="#555555")
    ax.text(*(zpos * 1.24), f"{p[0]:.2f}", ha="center", va="center", fontsize=6.8,
            color=lm.GREEN)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.3, 1.62); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8.5, loc="left")
    return p


def fig_forces():
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.95))
    a1 = fig.add_axes([0.0, 0.0, 0.31, 0.95])
    a2 = fig.add_axes([0.32, 0.0, 0.31, 0.95])
    pa = forces_panel(a1, 0.5, r"(a) $\tau = 0.5$")
    pb = forces_panel(a2, 0.1, r"(b) $\tau = 0.1$")
    print("p at tau=0.5", np.round(pa, 3)); print("p at tau=0.1", np.round(pb, 3))
    a1.text(-0.12, 1.12, "anchor", ha="right", fontsize=7, color=lm.ACCENT)
    a1.text(0.87, 0.36, "positive", ha="center", va="top", fontsize=7, color=lm.GREEN)
    a1.text(0.0, -0.2, "negatives", ha="center", fontsize=7, color="#666A70")
    ax = fig.add_axes([0.72, 0.2, 0.27, 0.66])
    s = np.linspace(-1, 1, 300)
    for tau, c in [(1.0, lm.GRAY), (0.5, lm.BLUE), (0.2, lm.PURPLE), (0.1, lm.ACCENT)]:
        ax.plot(s, np.exp((s - 1) / tau), color=c, lw=1.4)
    ax.text(-0.95, 0.30, r"$\tau=1$", color="#666A70", fontsize=7)
    ax.text(-0.45, 0.12, r"$0.5$", color=lm.BLUE, fontsize=7)
    ax.text(0.22, 0.12, r"$0.2$", color=lm.PURPLE, fontsize=7)
    ax.text(0.92, 0.03, r"$0.1$", color=lm.ACCENT, fontsize=7)
    ax.set_xlabel("similarity of negative, $s$", fontsize=7.5, labelpad=1)
    ax.set_ylabel("relative push", fontsize=7.5, labelpad=1)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=7)
    ax.set_title("(c) push on a negative", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch07_forces")


# ===================================================================== toy SimCLR
L = 32
tt = np.arange(L)


def bump(c, w):
    return np.exp(-0.5 * ((tt - c) / w) ** 2)


PROTOS = np.stack([bump(16, 2.0), bump(10, 1.5) + bump(22, 1.5), (np.abs(tt - 16) < 6) * 1.0,
                   np.clip(1 - np.abs(tt - 16) / 9, 0, 1) * np.sign(tt - 16 + 0.5)])
C = len(PROTOS)
CCOL = [lm.ACCENT, lm.BLUE, lm.GREEN, lm.PURPLE]


def make(n, r):
    y = r.integers(0, C, n); s = r.integers(0, L, n)
    return np.stack([np.roll(PROTOS[y[i]], s[i]) for i in range(n)]), y


def augment(x, r):
    n = len(x); s = r.integers(-6, 7, n)
    out = np.stack([np.roll(x[i], s[i]) for i in range(n)])
    out = out * r.uniform(0.6, 1.4, (n, 1)) + 0.15 * r.normal(size=out.shape)
    return out


def init(a, b, r):
    return [r.normal(size=(a, b)) * np.sqrt(2 / a), np.zeros(b)]


def fwd(x, p):
    W1, b1, W2, b2, W3, b3, W4, b4 = p
    a1 = x @ W1 + b1; h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2; h = np.maximum(a2, 0)
    a3 = h @ W3 + b3; g1 = np.maximum(a3, 0)
    u = g1 @ W4 + b4
    nu = np.linalg.norm(u, axis=1, keepdims=True)
    return x, a1, h1, a2, h, a3, g1, u, nu, u / nu


def loss_grad(x1, x2, p, tau):
    X = np.concatenate([x1, x2]); n = len(x1)
    x, a1, h1, a2, h, a3, g1, u, nu, z = fwd(X, p)
    S = z @ z.T / tau
    np.fill_diagonal(S, -np.inf)
    S = S - S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
    pos = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    m = 2 * n
    loss = -np.log(P[np.arange(m), pos]).mean()
    G = P.copy(); G[np.arange(m), pos] -= 1; G /= (m * tau)      # dL/d(z_i.z_k)
    dz = (G + G.T) @ z
    du = (dz - (dz * z).sum(1, keepdims=True) * z) / nu          # through u/|u|
    W1, b1, W2, b2, W3, b3, W4, b4 = p
    gW4 = g1.T @ du; gb4 = du.sum(0); d = du @ W4.T * (a3 > 0)
    gW3 = h.T @ d; gb3 = d.sum(0); d = d @ W3.T * (a2 > 0)
    gW2 = h1.T @ d; gb2 = d.sum(0); d = d @ W2.T * (a1 > 0)
    gW1 = x.T @ d; gb1 = d.sum(0)
    return loss, [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]


def one_shot(p, xte, yte, reps=40):
    """Nearest-neighbour accuracy with ONE labelled example per class (cosine)."""
    rr = np.random.default_rng(7); accs = []
    F = (lambda X: X) if p is None else (lambda X: fwd(X, p)[-1])
    b = F(xte); b = b / np.linalg.norm(b, axis=1, keepdims=True)
    for _ in range(reps):
        xs, ys = make(200, rr)
        idx = np.array([np.where(ys == c)[0][0] for c in range(C)])
        a = F(xs[idx]); a = a / np.linalg.norm(a, axis=1, keepdims=True)
        accs.append((np.argmax(b @ a.T, 1) == yte).mean())
    return np.mean(accs)


NSTEP = 6000


def fig_simclr():
    rng = np.random.default_rng(1)
    params = init(L, 64, rng) + init(64, 64, rng) + init(64, 32, rng) + init(32, 2, rng)
    xte, yte = make(1000, np.random.default_rng(99))
    xv, yv = make(400, np.random.default_rng(5))
    Z0 = fwd(xv, params)[-1]
    data, _ = make(4000, rng)
    m = [np.zeros_like(q) for q in params]; v = [np.zeros_like(q) for q in params]
    lr, tau = 2e-3, 0.5
    steps, accs = [0], [one_shot(params, xte, yte)]
    raw = one_shot(None, xte, yte)
    for step in range(1, NSTEP + 1):
        xb = data[rng.integers(0, len(data), 128)]
        loss, G = loss_grad(augment(xb, rng), augment(xb, rng), params, tau)
        for k in range(len(params)):
            m[k] = 0.9 * m[k] + 0.1 * G[k]; v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        if step % 200 == 0:
            steps.append(step); accs.append(one_shot(params, xte, yte))
    Z1 = fwd(xv, params)[-1]
    print("one-shot acc: raw", raw, "start", accs[0], "end", accs[-1]); print(np.round(accs, 2))

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.75))
    # (a) the four kinds of signal
    for c in range(C):
        ax = fig.add_axes([0.0, 0.70 - c * 0.215, 0.17, 0.17])
        ax.plot(tt, np.roll(PROTOS[c], 3 * c - 4), color=CCOL[c], lw=1.2)
        ax.set_ylim(-1.2, 1.2); ax.axis("off")
    fig.text(0.0, 0.93, "(a) four kinds of signal", fontsize=8.5)

    def ring(ax, Z, title):
        jit = 1 + 0.10 * np.random.default_rng(0).random(len(Z))
        ax.add_patch(Circle((0, 0), 1, fc="none", ec="#CCCCCC", lw=0.7))
        for c in range(C):
            q = Z[yv == c] * jit[yv == c, None]
            ax.scatter(q[:, 0], q[:, 1], s=4, color=CCOL[c], alpha=0.55, lw=0)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, fontsize=8.5, loc="left")
    ring(fig.add_axes([0.20, 0.0, 0.21, 0.87]), Z0, "(b) before training")
    ring(fig.add_axes([0.43, 0.0, 0.21, 0.87]), Z1, "(c) after training")
    ax = fig.add_axes([0.73, 0.22, 0.26, 0.62])
    ax.plot(steps, accs, color=lm.ACCENT, lw=1.6)
    ax.axhline(raw, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.axhline(0.25, color=lm.GRAY, lw=0.6, ls=":")
    ax.text(NSTEP, raw + 0.04, "raw signals", color="#666A70", fontsize=7, ha="right")
    ax.text(NSTEP, 0.25 - 0.1, "chance", color="#666A70", fontsize=7, ha="right")
    ax.set_ylim(0, 1.05); ax.set_xlim(0, NSTEP)
    ax.set_xticks([0, 2000, 4000, 6000]); ax.tick_params(labelsize=7)
    ax.set_xlabel("training step (no labels)", fontsize=7.5, labelpad=1)
    ax.set_ylabel("accuracy", fontsize=7.5, labelpad=1)
    ax.set_title("(d) one example per class", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch07_simclr_toy")


if __name__ == "__main__":
    fig_forces()
    fig_simclr()
