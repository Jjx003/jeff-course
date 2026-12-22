"""Ch 4: a toy river valley.

L(x, y) = l(x) + h/2 (y - g(x))^2, with a gently falling river l(x) and a
meandering river bed g(x). Noisy gradient descent: gradient plus isotropic
Gaussian noise (sigma = 1), seeded. 400 seeds. Constant LR vs the same run with the LR
decayed linearly to zero over the last 20% of steps (WSD).
Figure: ch04_river_toy.pdf.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm

H, AMP, K = 20.0, 0.5, 0.6
ell = lambda x: 1.5 * np.exp(-0.12 * x)
dell = lambda x: -0.18 * np.exp(-0.12 * x)
g = lambda x: AMP * np.sin(K * x)
dg = lambda x: AMP * K * np.cos(K * x)
L = lambda x, y: ell(x) + 0.5 * H * (y - g(x)) ** 2
T, ETA = 2000, 0.08


def run(lrs, seeds, sigma=1.0):
    """Vectorised over seeds: returns array (n_seeds, T, 4) of x, y, L, l(x)."""
    rng = np.random.default_rng(seeds)
    x = np.zeros(seeds); y = np.full(seeds, 0.6)
    out = []
    for eta in lrs:
        out.append(np.stack([x, y, L(x, y), ell(x)], -1))
        r = y - g(x)
        gx, gy = dell(x) - H * r * dg(x), H * r
        x = x - eta * (gx + sigma * rng.standard_normal(seeds))
        y = y - eta * (gy + sigma * rng.standard_normal(seeds))
    return np.stack(out, 1)


def check_formula(eta=0.05, h=H, n=200000, seed=1):
    """1-D check: y' = (1 - eta h) y - eta xi; E[h y^2 / 2] = eta / (2 (2 - eta h))."""
    rng = np.random.default_rng(seed)
    y, acc = 0.0, 0.0
    for t in range(n):
        y = (1 - eta * h) * y - eta * rng.standard_normal()
        if t > 1000:
            acc += 0.5 * h * y * y
    return acc / (n - 1001), eta / (2 * (2 - eta * h))


if __name__ == "__main__":
    print("excess loss check (sim, formula):", check_formula())
    lm.setup(accent="9A6B12")
    const = np.full(T, ETA)
    wsd = const.copy(); n = int(0.2 * T); wsd[-n:] = ETA * np.linspace(1, 0, n)
    C = run(const, 400)
    W = run(wsd, 400)
    print("final const", C[:, -50:, 2].mean(), "wsd", W[:, -50:, 2].mean(), "river const", C[:, -1, 3].mean())
    fig, (a0, a1) = lm.figure("wide", aspect=0.36, ncols=2,
                              gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25})
    xg = np.linspace(-0.5, 14.5, 400); yg = np.linspace(-1.3, 1.3, 200)
    XX, YY = np.meshgrid(xg, yg)
    a0.contourf(XX, YY, np.log(L(XX, YY)), levels=20, cmap=lm.cmap(), alpha=0.75)
    a0.plot(xg, g(xg), color="white", lw=1.2, ls="--")
    tr = C[0]; trw = W[0]
    k = T - n
    a0.plot(tr[:k, 0], tr[:k, 1], color=lm.BLUE, lw=0.35, alpha=0.9)
    a0.plot(trw[k:, 0], trw[k:, 1], color=lm.CORAL, lw=0.9)
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    a0.text(0.3, 1.1, "constant LR: bounces between the walls", fontsize=7.5, color=lm.BLUE, bbox=box)
    a0.annotate("LR decays: settles\nonto the river bed", xy=(trw[-1, 0], trw[-1, 1]), xytext=(8.3, -1.1),
                fontsize=7.5, color=lm.CORAL, bbox=box,
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, connectionstyle="arc3,rad=0.2"))
    a0.set_xlabel("$x$ (along the river)"); a0.set_ylabel("$y$ (across the valley)")
    a0.set_xlim(-0.5, 14.5); a0.set_ylim(-1.3, 1.3)
    a0.set_title("(a) the valley, seen from above", loc="left")
    st = np.arange(T)
    a1.plot(st, C[:, :, 2].mean(0), color=lm.BLUE, lw=1.1)
    a1.plot(st[k - 1:], W[:, k - 1:, 2].mean(0), color=lm.CORAL, lw=1.5)
    a1.plot(st, C[:, :, 3].mean(0), color=lm.TEAL, lw=1.3, ls="--")
    a1.axvline(k, color=lm.GRAY, lw=0.6, ls=":")
    a1.text(1000, 0.72, "constant LR", color=lm.BLUE, fontsize=7.5)
    a1.text(520, 0.36, "river height $\\ell(x_t)$:\nthe hidden progress", color=lm.TEAL, fontsize=7.5)
    a1.text(1985, 0.36, "LR decay", color=lm.CORAL, fontsize=7.5, ha="right", va="top")
    a1.text(k + 15, 0.93, "decay\nstarts", color=lm.GRAY, fontsize=7, va="top")
    a1.set_xlim(500, 2000); a1.set_ylim(0.3, 0.95)
    a1.set_xlabel("step"); a1.set_ylabel("loss (mean of 400 seeds)")
    a1.set_title("(b) loss over time", loc="left")
    lm.save(fig, __file__, "ch04_river_toy")
