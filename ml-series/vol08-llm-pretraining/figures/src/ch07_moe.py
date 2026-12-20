"""Chapter 7: mixture-of-experts routing.

ch07_balance  A real (tiny) MoE trained in NumPy. Tokens are 2-D points from
              8 well-separated clusters on a circle; each cluster has its own
              linear target y = a_c . x + b_c (synthetic task). The layer has
              8 linear experts and a linear router with Switch-style top-1
              routing (output = p_e * expert_e(x)). Adam, 4,000 steps of 256
              tokens. Left: no balancing loss. Right: auxiliary loss
              alpha * E * sum_i f_i P_i with alpha = 1 (a value tuned for this
              toy). Top: share of held-out tokens per expert during training.
              Bottom: which expert the router picks at each input point.
ch07_touch    Expected fraction of experts that at least one token in a batch
              of B is routed to, if routing were uniform at random:
              1 - (1 - k/E)^B, checked against simulation.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
C = E = 8
COLS = [A, lm.CORAL, lm.GREEN, lm.GOLD, lm.BLUE, lm.PURPLE, lm.GRAY, lm.TEAL]


def make_data(rng, n):
    c = rng.integers(0, C, n)
    ang = 2 * np.pi * c / C
    x = np.stack([np.cos(ang), np.sin(ang)], 1) * 2.0 + 0.18 * rng.normal(size=(n, 2))
    return x, c


def softmax(z):
    z = z - z.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True)


def train(alpha, seed=2, steps=4000, lr=0.01, B=256, every=20):
    rng = np.random.default_rng(seed); trng = np.random.default_rng(1000)
    Wt = trng.normal(size=(C, 2)); bt = trng.normal(size=C)
    Wr = rng.normal(size=(2, E)) * 0.01; br = np.zeros(E)
    We = rng.normal(size=(E, 2)) * 0.1; be = np.zeros(E)
    params = [Wr, br, We, be]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    xe, ce = make_data(np.random.default_rng(123), 4000)
    ye = np.einsum("nd,nd->n", xe, Wt[ce]) + bt[ce]

    def fwd(x):
        P = softmax(x @ Wr + br); e = P.argmax(1); g = P[np.arange(len(x)), e]
        ex = np.einsum("nd,nd->n", x, We[e]) + be[e]
        return P, e, g, ex, g * ex

    T, U, Ls = [], [], []
    for t in range(1, steps + 1):
        x, c = make_data(rng, B); y = np.einsum("nd,nd->n", x, Wt[c]) + bt[c]
        P, e, g, ex, yh = fwd(x); r = yh - y
        f = np.bincount(e, minlength=E) / B
        dyh = 2 * r / B; dex = dyh * g; dg = dyh * ex
        gWe = np.zeros_like(We); gbe = np.zeros_like(be)
        np.add.at(gWe, e, dex[:, None] * x); np.add.at(gbe, e, dex)
        dP = np.zeros_like(P); dP[np.arange(B), e] = dg
        dP += alpha * E * f[None, :] / B          # d/dP of alpha*E*sum_i f_i*mean_n P_ni
        dlog = P * (dP - (dP * P).sum(1, keepdims=True))
        for p, gr, mm, vv in zip(params, [x.T @ dlog, dlog.sum(0), gWe, gbe], m, v):
            mm *= 0.9; mm += 0.1 * gr; vv *= 0.999; vv += 0.001 * gr ** 2
            p -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        if t % every == 0 or t == 1:
            P, e, g, ex, yhe = fwd(xe)
            T.append(t); U.append(np.bincount(e, minlength=E) / len(xe)); Ls.append(np.mean((yhe - ye) ** 2))
    return np.array(T), np.array(U), np.array(Ls), (Wr, br), (xe, ce), ye.var()


runs = {}
for alpha in [0.0, 1.0]:
    T, U, Ls, (Wr, br), (xe, ce), vy = train(alpha)
    runs[alpha] = (T, U, Ls, Wr, br, xe, ce)
    print(f"alpha={alpha}: final loss {Ls[-1]:.3f} (target variance {vy:.2f}); "
          f"experts used {np.sum(U[-1] > 0.005)}; shares {np.round(np.sort(U[-1])[::-1], 3)}")

fig, axs = plt.subplots(2, 2, figsize=(lm.WIDTHS["wide"], 4.9),
                        gridspec_kw=dict(height_ratios=[1, 1.25], hspace=0.42, wspace=0.28))
titles = {0.0: "no balancing loss", 1.0: "with the balancing loss"}
for col, alpha in enumerate([0.0, 1.0]):
    T, U, Ls, Wr, br, xe, ce = runs[alpha]
    ax = axs[0, col]
    order = np.argsort(-U[-1])
    ax.stackplot(T, (U[:, order]).T, colors=[COLS[k] for k in order], alpha=0.9, lw=0)
    ax.set_xlim(1, T[-1]); ax.set_ylim(0, 1)
    ax.set_xlabel("training step", labelpad=1)
    ax.set_ylabel("share of tokens", labelpad=2)
    used = int(np.sum(U[-1] > 0.005))
    ax.set_title(f"({'ab'[col]}) {titles[alpha]}: {used} of 8 experts used", fontsize=8.5, loc="left")
    ax = axs[1, col]
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 400), np.linspace(-3, 3, 400))
    grid = np.stack([g1.ravel(), g2.ravel()], 1)
    owner = (grid @ Wr + br).argmax(1).reshape(g1.shape)
    ax.imshow(owner, extent=(-3, 3, -3, 3), origin="lower", cmap=ListedColormap(COLS), vmin=-0.5,
              vmax=7.5, alpha=0.28, interpolation="nearest")
    ax.contour(g1, g2, owner, levels=np.arange(-0.5, 8), colors="white", linewidths=0.8)
    sub = slice(0, 800)
    eown = (xe[sub] @ Wr + br).argmax(1)
    ax.scatter(xe[sub, 0], xe[sub, 1], s=3, c=[COLS[k] for k in eown], lw=0)
    ax.set_aspect("equal"); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("$x_1$", labelpad=0); ax.set_ylabel("$x_2$", labelpad=0)
    ax.set_title(f"({'cd'[col]}) who owns which inputs", fontsize=8.5, loc="left")
    ax.text(0, 0, f"test error\n{Ls[-1]:.3f}", fontsize=7.5, ha="center", va="center", color=lm.INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
lm.save(fig, __file__, "ch07_balance")

# ---------------------------------------------------------------- touch
rng = np.random.default_rng(0)
fig, ax = lm.figure("margin", aspect=1.05)
Bs = np.unique(np.round(np.logspace(0, 9, 60, base=2)).astype(int))
for (E_, k_, col, lab) in [(8, 2, lm.CORAL, "8 experts,\ntop-2"), (256, 8, A, "256 experts,\ntop-8")]:
    ax.plot(Bs, 1 - (1 - k_ / E_) ** Bs, color=col, lw=1.4)
    sim = []
    for Bv in [1, 4, 16, 64, 256]:
        hits = [len(np.unique(np.concatenate([rng.choice(E_, k_, replace=False) for _ in range(Bv)]))) / E_
                for _ in range(200)]
        sim.append((Bv, np.mean(hits)))
    sim = np.array(sim)
    ax.scatter(sim[:, 0], sim[:, 1], s=8, color=col, zorder=3, lw=0)
    print(E_, k_, "sim", sim, "formula", 1 - (1 - k_ / E_) ** sim[:, 0])
ax.set_xscale("log", base=2)
ax.set_xticks([1, 8, 64, 512]); ax.set_xticklabels(["1", "8", "64", "512"])
ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1])
ax.text(1.05, 1.0, "8 experts\ntop-2", color=lm.CORAL, fontsize=7, va="top")
ax.text(40, 0.22, "256 experts\ntop-8", color=A, fontsize=7)
ax.set_xlabel("tokens in the batch", fontsize=7.5, labelpad=1)
ax.set_ylabel("share of experts read", fontsize=7.5, labelpad=1)
ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch07_touch")
