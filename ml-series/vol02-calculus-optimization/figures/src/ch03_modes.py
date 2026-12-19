"""Chapter 3, Section 4: the cost of a full gradient by three methods, measured.
A small tanh network f: R^n -> R (two hidden layers of 256 units) is
differentiated with respect to its n inputs by (i) central differences,
(ii) forward mode (n Jacobian-vector products), (iii) reverse mode (one
vector-Jacobian product). Wall-clock times are divided by the time of one
plain evaluation of f, so the numbers are 'cost in forward passes'."""
import os, sys, pathlib, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # single thread: steadier timings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="6C3483")
H = 256
rng = np.random.default_rng(3)


def make(n):
    return (rng.standard_normal((H, n)) / np.sqrt(n),
            rng.standard_normal((H, H)) / np.sqrt(H),
            rng.standard_normal(H) / np.sqrt(H))


def f(P, x):
    W1, W2, w3 = P
    return w3 @ np.tanh(W2 @ np.tanh(W1 @ x))


def grad_reverse(P, x):
    W1, W2, w3 = P
    h1 = np.tanh(W1 @ x); h2 = np.tanh(W2 @ h1)          # forward sweep (stored)
    g_a2 = w3 * (1 - h2 ** 2)                              # backward sweep
    g_a1 = (W2.T @ g_a2) * (1 - h1 ** 2)
    return W1.T @ g_a1


def jvp(P, x, v):
    W1, W2, w3 = P
    a1, da1 = W1 @ x, W1 @ v
    h1 = np.tanh(a1); dh1 = (1 - h1 ** 2) * da1
    a2, da2 = W2 @ h1, W2 @ dh1
    h2 = np.tanh(a2); dh2 = (1 - h2 ** 2) * da2
    return w3 @ dh2


def grad_forward(P, x):
    I = np.eye(len(x))
    return np.array([jvp(P, x, I[i]) for i in range(len(x))])


def grad_numeric(P, x, h=1e-5):
    I = np.eye(len(x))
    return np.array([(f(P, x + h * I[i]) - f(P, x - h * I[i])) / (2 * h) for i in range(len(x))])


def best_time(fn, reps):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best


def main():
    ns = np.array([8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    res = {"num": [], "fwd": [], "rev": []}
    for n in ns:
        P = make(n); x = rng.standard_normal(n)
        g = grad_reverse(P, x)
        assert np.allclose(g, grad_forward(P, x)) and np.allclose(g, grad_numeric(P, x), atol=1e-6)
        k = 300
        tf = best_time(lambda: [f(P, x) for _ in range(k)], 7) / k
        res["rev"].append(best_time(lambda: [grad_reverse(P, x) for _ in range(k)], 7) / k / tf)
        res["fwd"].append(best_time(lambda: grad_forward(P, x), 3) / tf)
        res["num"].append(best_time(lambda: grad_numeric(P, x), 3) / tf)
    for key in res:
        res[key] = np.array(res[key])
    print("n:", ns); [print(k, np.round(v, 2)) for k, v in res.items()]

    fig, ax = lm.figure("text", aspect=0.6)
    ax.loglog(ns, res["fwd"], "o-", color=lm.BLUE, ms=3.5, lw=1.6)
    ax.loglog(ns, res["num"], "s--", color=lm.GRAY, ms=3.0, lw=1.2, dashes=(4, 2.5))
    ax.loglog(ns, res["rev"], "o-", color=lm.CORAL, ms=3.5, lw=1.8)
    ax.text(36, 190, "central differences ($2n$ evaluations)", color="#5d626b",
            fontsize=8, ha="center", va="bottom", rotation=31)
    ax.text(330, 330, "forward mode ($n$ JVPs)", color=lm.BLUE,
            fontsize=8, ha="center", va="top", rotation=31)
    ax.text(ns[-1] * 1.12, res["rev"][-1], "reverse mode\n(one VJP)", color=lm.CORAL,
            fontsize=8, ha="left", va="center")
    ax.set_xlim(6, 2400); ax.set_ylim(0.8, 2e4)
    ax.set_xlabel("number of inputs $n$ (log scale)", labelpad=2)
    ax.set_ylabel("cost of the full gradient\n(in evaluations of $f$)", labelpad=2)
    ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10", "100", "1000"])
    ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1000", "10 000"])
    lm.save(fig, __file__, "ch03_cost")


if __name__ == "__main__":
    main()
