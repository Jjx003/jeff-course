"""Chapter 4: the forget-gate bias sets how far back an untrained LSTM can hear.

Delayed recall with L = 100 (see ch04_cells.py), 32 units, three networks per
setting.
  ch04_forgetbias.pdf  (a) at initialisation: how strongly the output logit
                       responds to the input bit at step k,
                       |d logit / d x_{k,0}| (geometric mean over 3 networks x
                       256 sequences), for a vanilla RNN and for LSTMs whose
                       forget-gate bias starts at 0, 1, 2 or 3;
                       (b) training loss of those LSTMs (mean of 3 seeds).
Runtime: a few minutes on four CPU cores with --rerun; by default the script
replots the cached results in .ch04_forgetbias_results.npz (a second or two).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import ch04_cells as C  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

L = 100
BIASES = [0.0, 1.0, 2.0, 3.0]


def influence(kind, kb):
    P = C.init(kind, 3, 32, np.random.default_rng(0), kb)
    X, _ = C.make_batch(np.random.default_rng(7), 3, 256, L)
    p, h, cache = C.forward(kind, P, X)
    _, dx = C.backward(kind, P, cache, h, np.ones_like(p))
    return np.exp(np.log(np.abs(dx) + 1e-300).mean(axis=(1, 2)))     # (L,)


def job(kb):
    _, acc, losses = C.train("lstm", L, S=3, keep_bias=kb)
    print(f"bias {kb}: acc {np.round(acc, 3)}", flush=True)
    return losses


def plot(inf, curves):
    cols = {0.0: lm.GRAY, 1.0: lm.GOLD, 2.0: lm.BLUE, 3.0: lm.ACCENT}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                                 gridspec_kw=dict(wspace=0.3))
    k = np.arange(1, L + 1)
    a1.semilogy(k, inf[("rnn", 1.0)], color=lm.INK, lw=1.4, ls=(0, (4, 2)))
    for b in BIASES:
        a1.semilogy(k, inf[("lstm", b)], color=cols[b], lw=1.7)
    a1.set_xlim(1, L + 1)
    a1.set_ylim(1e-21, 30)
    a1.set_yticks([1e-20, 1e-15, 1e-10, 1e-5, 1])
    a1.set_xlabel("position $k$ of the input bit (output read after step 100)")
    a1.set_ylabel(r"$|\partial\,\mathrm{logit}\,/\,\partial x_{k}|$")
    a1.set_title("(a) sensitivity to step $k$, before training", loc="left", fontsize=8.5)
    for b, fac in zip(BIASES, [1 / 40, 1 / 300, 1 / 25, 6.0]):
        a1.text(4, inf[("lstm", b)][3] * fac, f"LSTM, $b_f={b:g}$", color=cols[b],
                fontsize=7.5, va="center")
    # label the dashed vanilla-RNN line along its slope, just above it
    r = inf[("rnn", 1.0)]
    p0, p1 = a1.transData.transform([(24, r[23]), (44, r[43])])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    a1.text(43, r[42] * 6, "vanilla RNN", color=lm.INK, fontsize=7.5, rotation=ang,
            rotation_mode="anchor", va="bottom", ha="left")

    w = 5
    ker = np.ones(w) / w
    for b, lc in zip(BIASES, curves):
        m = np.convolve(lc.mean(1), ker, mode="valid")
        a2.semilogx(np.arange(w, len(lc) + 1), m, color=cols[b], lw=1.7)
    a2.axhline(np.log(2), color=lm.GRAY, lw=0.7, ls=(0, (4, 3)), zorder=0)
    a2.text(1100, np.log(2) + 0.045, "$b_f = 0$ and $1$: stuck at chance ($\\ln 2$)",
            color=lm.GOLD, fontsize=7.5, ha="right")
    a2.text(5.6, 0.30, "$b_f=3$", color=lm.ACCENT, fontsize=7.5)
    a2.text(30, 0.30, "$b_f=2$", color=lm.BLUE, fontsize=7.5)
    a2.set_ylim(-0.03, 0.85)
    a2.set_xlim(w, 1200)
    a2.set_xlabel("training update (log scale)")
    a2.set_ylabel("training loss (nats)")
    a2.set_title("(b) training those LSTMs on delay $L=100$", loc="left", fontsize=8.5)
    lm.save(fig, __file__, "ch04_forgetbias")


CACHE = HERE / ".ch04_forgetbias_results.npz"

if __name__ == "__main__" and CACHE.exists() and "--rerun" not in sys.argv:
    # Training takes a few minutes; by default replot the cached results of the
    # last full run (python3 ch04_forgetbias.py --rerun recomputes them).
    d = np.load(CACHE)
    inf = {("rnn", 1.0): d["inf_rnn_1"]}
    for b in BIASES:
        inf[("lstm", b)] = d[f"inf_lstm_{b:g}"]
    plot(inf, list(d["curves"]))
elif __name__ == "__main__":
    inf = {("rnn", 1.0): influence("rnn", 1.0)}
    for b in BIASES:
        inf[("lstm", b)] = influence("lstm", b)
    for k, v in inf.items():
        print(k, "influence of step 1: %.1e   step 100: %.1e" % (v[0], v[-1]))
    with Pool(4) as pool:
        curves = pool.map(job, BIASES, chunksize=1)

    np.savez(HERE / ".ch04_forgetbias_results.npz", curves=np.array(curves),
             **{f"inf_{a}_{b:g}": v for (a, b), v in inf.items()})
    plot(inf, curves)
