"""Ch 6: linear pieces of random ReLU networks along a line (Hanin & Rolnick 2019 style).

Networks 1 -> (width w) x depth L -> 1 with PyTorch-default-style init
(He-uniform weights, uniform biases with bound 1/sqrt(fan_in)). We count the
linear pieces of the network restricted to x in [-1, 1] by detecting changes
of the ReLU on/off pattern on a grid of 400,001 points. Ten nets per shape,
numpy, seeded. The dashed curves are the on-paper ceiling (w+1)^L.
Cached in figures/data/ch06_regions.json.
"""
import sys, json, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np
import lmstyle as lm

DATA = HERE.parents[1] / "data" / "ch06_regions.json"
DEPTHS = [1, 2, 4, 8]
NEURONS = [16, 32, 64, 128, 256]


def count(rng, widths, x, chunk=20000):
    params = []
    for a, b in zip(widths[:-2], widths[1:-1]):
        lim = 1 / np.sqrt(a)
        params.append((rng.uniform(-lim, lim, (a, b)) * np.sqrt(6), rng.uniform(-lim, lim, b)))
    changes, prev = 0, None
    for i in range(0, len(x), chunk):          # chunked to keep memory small
        h = x[i:i + chunk, None]; pats = []
        for W, bb in params:
            z = h @ W + bb; pats.append(z > 0); h = np.maximum(z, 0)
        P = np.concatenate(pats, 1)
        if prev is not None:
            P = np.concatenate([prev, P], 0)
        changes += int((P[1:] != P[:-1]).any(1).sum()); prev = P[-1:]
    return 1 + changes


def experiment():
    rng = np.random.default_rng(0); x = np.linspace(-1, 1, 400001)
    return {str(L): [[count(rng, [1] + [N // L] * L + [1], x) for _ in range(10)] for N in NEURONS] for L in DEPTHS}


if __name__ == "__main__":
    if not DATA.exists():
        DATA.write_text(json.dumps(experiment()))
    res = json.loads(DATA.read_text())
    lm.setup(accent="9A6B12")
    fig, ax = lm.figure("text", aspect=0.62)
    cols = {1: lm.GOLD, 2: lm.BLUE, 4: lm.PURPLE, 8: lm.CORAL}
    N = np.array(NEURONS)
    for L in DEPTHS:
        R = np.array(res[str(L)])
        ax.plot(N, R.mean(1), color=cols[L], marker="o", ms=3.5, lw=1.6, zorder=3)
        if L > 1:
            ax.plot(N, (N / L + 1.0) ** L, color=cols[L], lw=0.9, ls="--", alpha=0.8)
    ax.plot(N, N + 1, color=cols[1], lw=0.9, ls="--", alpha=0.8)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(N); ax.set_xticklabels([str(n) for n in N])
    ax.set_xlabel("total hidden neurons (width × depth)")
    ax.set_ylabel("linear pieces on $[-1, 1]$")
    for L in (2, 4, 8):
        ax.text(N[-1] * 1.1, (N[-1] / L + 1.0) ** L, f"ceiling, depth {L}", color=cols[L], fontsize=7.5, va="center")
    ax.text(N[-1] * 1.1, np.array(res["8"]).mean(1)[-1], "measured", color=lm.INK, fontsize=7.5, va="center")
    for L in DEPTHS:
        ax.text(15, np.array(res[str(L)]).mean(1)[0] * (1.0 + 0.0), "", fontsize=1)
    lm.annotate(ax, "depths 1, 2, 4 and 8 all give\nroughly 0.8 pieces per neuron", (170, 140), (75, 2.0), color=lm.INK)
    ax.set_xlim(13, 300); ax.set_ylim(1, 3e12)
    lm.save(fig, __file__, "ch06_regions")
