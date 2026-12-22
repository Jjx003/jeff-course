"""Ch07: transfer in a linear toy. Fine-tuning = ridge pulled toward the pretrained
weights instead of toward zero. 'Effective data transferred' is the horizontal gap."""
import sys, pathlib, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

P, S2, R2 = 100, 0.25, 1.0
rng = np.random.default_rng(21)
ns = np.unique(np.round(np.logspace(np.log10(3), np.log10(3000), 28)).astype(int))
TR = 120
# (name, squared distance of the starting point from w*, which centre the ridge pulls toward)
cases = [("scratch", None), ("near", 0.1), ("far", 2.0)]


def err_for(n, d2):
    es = []
    for _ in range(TR):
        w = rng.standard_normal(P) * np.sqrt(R2 / P)
        if d2 is None:
            w0, lam = np.zeros(P), S2 * P / R2
        else:
            w0 = w + rng.standard_normal(P) * np.sqrt(d2 / P)
            # tuned on held-out data in practice; here we use the value that is optimal
            # if we believed the starting point were this close
            lam = S2 * P / d2
        X = rng.standard_normal((n, P))
        y = X @ w + np.sqrt(S2) * rng.standard_normal(n)
        wh = w0 + np.linalg.solve(X.T @ X + lam * np.eye(P), X.T @ (y - X @ w0))
        es.append(np.sum((wh - w) ** 2) + S2)
    return float(np.mean(es))


CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "ch07_transfer.json"
if CACHE.exists():
    D = json.loads(CACHE.read_text())
else:
    D = {"ns": ns.tolist()}
    for name, d2 in cases:
        D[name] = [err_for(int(n), d2) for n in ns]
    CACHE.write_text(json.dumps(D))
ns = np.array(D["ns"])
sc, ne, fa = (np.array(D[k]) for k in ("scratch", "near", "far"))


def n_scratch_for(e):
    """Invert the (decreasing) scratch curve by log-log interpolation."""
    return float(np.exp(np.interp(-np.log(e), -np.log(sc), np.log(ns))))


n0 = 20
e0 = float(np.exp(np.interp(np.log(n0), np.log(ns), np.log(ne))))
neff = n_scratch_for(e0)
print("near @ n=20:", e0, "scratch needs", neff, "-> transferred", neff - n0)
fig, ax = lm.figure("text", aspect=0.62)
ax.plot(ns, sc, color=lm.GRAY, lw=1.6)
ax.plot(ns, ne, color=lm.ACCENT, lw=1.9)
ax.plot(ns, fa, color=lm.CORAL, lw=1.6, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(3, 3000)
ax.axhline(S2, color=lm.GRAY, lw=0.6, ls=":")
ax.annotate("", xy=(neff, e0), xytext=(n0, e0),
            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9, shrinkA=0, shrinkB=0))
ax.plot([n0], [e0], "o", color=lm.ACCENT, ms=4)
ax.text(np.sqrt(n0 * neff), e0 * 1.06, f"effective data\ntransferred $\\approx {neff - n0:.0f}$",
        ha="center", va="bottom", fontsize=7.5)
ax.text(5, 1.33, "from scratch", color=lm.GRAY, fontsize=8)
ax.text(4, 0.47, "fine-tune from a\nnearby start", color=lm.ACCENT, fontsize=8)
ax.text(230, 0.95, "fine-tune from a\nfar-away start", color=lm.CORAL, fontsize=8)
ax.set_xlabel(r"target-task examples $N$ ($D=100$)")
ax.set_ylabel("test mean squared error")
ax.set_yticks([0.25, 0.5, 1, 2])
ax.set_yticklabels(["0.25", "0.5", "1", "2"])
from matplotlib.ticker import NullFormatter
ax.yaxis.set_minor_formatter(NullFormatter())
lm.save(fig, __file__, "ch07_transfer")
