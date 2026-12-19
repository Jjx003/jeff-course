"""Chapter 3: the delayed-recall experiment.

Task: a sequence of length L. At step 1 the input carries a bit b = +-1 on
channel 0; at steps 2..L channel 1 carries random +-1 "distractor" bits. After
reading the whole sequence the network must output b (logistic output on h_L).
A vanilla tanh RNN with 32 hidden units (orthogonal initialisation, Adam,
gradient-norm clipping at 1) is trained from scratch for each delay L and seed.

  ch03_delay.pdf  (a) test accuracy vs. delay; (b) at initialisation, how much
                  smaller the gradient reaching h_1 is than the gradient at h_L.
Runtime: under a minute on one CPU core.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

DELAYS = [5, 10, 15, 20, 25, 30, 40, 50, 60]
SEEDS, STEPS, H, BATCH, LR = 4, 1200, 32, 64, 3e-3


def batch(rng, n, L):
    X = np.zeros((n, L, 2))
    b = rng.choice([-1.0, 1.0], n)
    X[:, 0, 0] = b
    X[:, 1:, 1] = rng.choice([-1.0, 1.0], (n, L - 1))
    return X, (b > 0).astype(float)


def run(L, seed):
    rng = np.random.default_rng(seed)
    P = {"U": rng.normal(0, 1, (2, H)) / math.sqrt(2),
         "W": np.linalg.qr(rng.normal(size=(H, H)))[0],
         "b": np.zeros(H), "v": rng.normal(0, 1 / math.sqrt(H), H), "c": np.zeros(1)}

    def fb(X, y, grads=True):
        n = X.shape[0]
        hs = np.zeros((n, L + 1, H))
        for t in range(L):
            hs[:, t + 1] = np.tanh(X[:, t] @ P["U"] + hs[:, t] @ P["W"] + P["b"])
        p = 1 / (1 + np.exp(-(hs[:, -1] @ P["v"] + P["c"])))
        acc = np.mean((p > 0.5) == (y > 0.5))
        if not grads:
            return acc
        dz = (p - y) / n
        G = {"v": hs[:, -1].T @ dz, "c": np.array([dz.sum()]),
             "U": np.zeros_like(P["U"]), "W": np.zeros_like(P["W"]), "b": np.zeros(H)}
        dh = np.outer(dz, P["v"])
        norms = np.zeros(L)
        for t in reversed(range(L)):
            norms[t] = np.linalg.norm(dh)            # ||dLoss/dh_{t+1}||
            da = dh * (1 - hs[:, t + 1] ** 2)
            G["U"] += X[:, t].T @ da
            G["W"] += hs[:, t].T @ da
            G["b"] += da.sum(0)
            dh = da @ P["W"].T
        return G, norms

    _, n0 = fb(*batch(rng, 512, L))
    ratio = n0[0] / n0[-1]
    M = {k: np.zeros_like(v) for k, v in P.items()}
    S = {k: np.zeros_like(v) for k, v in P.items()}
    for it in range(1, STEPS + 1):
        G, _ = fb(*batch(rng, BATCH, L))
        gn = math.sqrt(sum((g ** 2).sum() for g in G.values()))
        if gn > 1.0:
            G = {k: g / gn for k, g in G.items()}
        for k in P:
            M[k] = 0.9 * M[k] + 0.1 * G[k]
            S[k] = 0.999 * S[k] + 0.001 * G[k] ** 2
            P[k] -= LR * M[k] / (1 - 0.9 ** it) / (np.sqrt(S[k] / (1 - 0.999 ** it)) + 1e-8)
    return fb(*batch(np.random.default_rng(10_000 + seed), 4000, L), grads=False), ratio


acc = np.zeros((len(DELAYS), SEEDS))
rat = np.zeros((len(DELAYS), SEEDS))
for i, L in enumerate(DELAYS):
    for s in range(SEEDS):
        acc[i, s], rat[i, s] = run(L, s)
    print(f"L={L:3d}  acc {np.round(acc[i], 3)}  grad ratio (geo-mean) "
          f"{np.exp(np.log(rat[i]).mean()):.2e}", flush=True)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(wspace=0.32))
D = np.array(DELAYS)
for s in range(SEEDS):
    a1.plot(D + (s - 1.5) * 0.45, acc[:, s], "o", ms=3.2, color=lm.ACCENT, alpha=0.45, mew=0)
a1.plot(D, acc.mean(1), color=lm.ACCENT, lw=1.8)
a1.axhline(0.5, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)))
a1.text(D[-1], 0.535, "chance", color=lm.GRAY, fontsize=8, ha="right")
a1.set_ylim(0.4, 1.05)
a1.set_xlim(0, D[-1] + 3)
a1.set_xlabel("delay $L$ (steps between the bit and the question)")
a1.set_ylabel("test accuracy")
a1.set_title("(a) after training (4 seeds per delay)", loc="left", fontsize=8.5)

g = np.exp(np.log(rat).mean(1))
a2.semilogy(D, g, "-o", color=lm.CORAL, ms=3.5, lw=1.8)
a2.set_xlim(0, D[-1] + 3)
a2.set_xlabel("delay $L$")
a2.set_ylabel(r"$\|\partial\mathcal{L}/\partial\mathbf{h}_1\| \;/\; "
              r"\|\partial\mathcal{L}/\partial\mathbf{h}_L\|$")
a2.set_title("(b) gradient reaching step 1, at initialisation", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_delay")
