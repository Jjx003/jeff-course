"""Ch 6: how many key-value pairs fit in a fixed-size memory? (no training)

Random unit keys and values in d_k = 32 dimensions. Store M pairs with four
rules, then query with each stored key and decode by nearest stored value.
  outer product (linear attention):  S = sum_i v_i k_i^T
  delta rule, one pass, beta = 1:    S <- S + (v_i - S k_i) k_i^T
  best linear map (least squares):   S = V K^+
  softmax over a cache of all pairs: sum_i softmax(beta k_i.q) v_i, beta = sqrt(d_k)
Five independent trials per M (numpy, seeded). Inspired by the CS 312
lecture on time mixing.
"""
import sys, json, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np
import lmstyle as lm

DATA = HERE.parents[1] / "data" / "ch06_memory.json"
DK = 32
MS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096]


def experiment():
    rng = np.random.default_rng(0)
    unit = lambda n: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(rng.standard_normal((n, DK)))
    out = {k: {"acc": [], "err": []} for k in ("outer", "delta", "lsq", "softmax")}
    for M in MS:
        accs = {k: [] for k in out}; errs = {k: [] for k in out}
        for trial in range(5):
            K, V = unit(M), unit(M)
            q = rng.choice(M, size=min(256, M), replace=False)
            reads = {"outer": (V.T @ K @ K[q].T).T}
            S = np.zeros((DK, DK))
            for i in range(M):
                S += np.outer(V[i] - S @ K[i], K[i])
            reads["delta"] = (S @ K[q].T).T
            reads["lsq"] = (V.T @ np.linalg.pinv(K.T) @ K[q].T).T
            L = np.sqrt(DK) * K[q] @ K.T
            A = np.exp(L - L.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
            reads["softmax"] = A @ V
            for k, R in reads.items():
                accs[k].append(float(((R @ V.T).argmax(1) == q).mean()))
                errs[k].append(float((np.linalg.norm(R - V[q], axis=1) ** 2).mean()))
        for k in out:
            out[k]["acc"].append(float(np.mean(accs[k]))); out[k]["err"].append(float(np.mean(errs[k])))
    return out


if __name__ == "__main__":
    if not DATA.exists():
        DATA.write_text(json.dumps(experiment()))
    res = json.loads(DATA.read_text())
    lm.setup(accent="9A6B12")
    fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2)
    sty = {"outer": (lm.BLUE, "outer product\n(linear attention)"), "delta": (lm.GREEN, "delta rule"),
           "lsq": (lm.PURPLE, "best linear map"), "softmax": (lm.ACCENT, "softmax over\na growing cache")}
    for k, (c, lab) in sty.items():
        a1.plot(MS, res[k]["acc"], color=c, marker="o", ms=2.5)
        a2.plot(MS, res[k]["err"], color=c, marker="o", ms=2.5)
    # direct labels
    a1.text(1100, 0.94, sty["softmax"][1], color=sty["softmax"][0], fontsize=7.5, ha="center", va="top")
    lm.annotate(a1, "outer product", (128, 0.45), (330, 0.30), color=lm.BLUE)
    lm.annotate(a1, "best\nlinear map", (100, 0.8), (330, 0.58), color=lm.PURPLE)
    lm.annotate(a1, "delta rule", (44, 0.62), (5, 0.42), color=lm.GREEN)
    for a in (a1, a2):
        a.set_xscale("log", base=2); a.axvline(DK, color=lm.GRAY, lw=0.7, ls="--")
        a.set_xlabel("pairs stored, $M$")
    a1.text(DK * 1.08, 0.08, "$M = d_k$", color=lm.GRAY, fontsize=7.5)
    a1.set_ylabel("retrieval accuracy"); a1.set_ylim(-0.02, 1.04)
    a1.set_title("(a) can we pick out the right value?", fontsize=8.5, loc="left")
    a2.set_yscale("log"); a2.set_ylabel(r"squared error $\|\hat{\mathbf{v}}-\mathbf{v}\|^2$")
    Mg = np.array(MS, float)
    a2.plot(Mg, (Mg - 1) / DK + 1e-9, color=lm.GRAY, lw=0.8, ls=":")
    a2.text(40, 12, r"$(M-1)/d_k$", color=lm.GRAY, fontsize=7.5)
    a2.axhline(1.0, color=lm.GRAY, lw=0.6)
    a2.text(4.5, 1.5, "error = signal", color=lm.GRAY, fontsize=7.5)
    a2.set_ylim(1e-3, 300)
    a2.set_title("(b) how much interference?", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_memory")
