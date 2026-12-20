"""Chapter 3: choosing the step h for a gradient check.
 - ch03_gradcheck: relative error of one-sided and centred finite differences
   against the exact (backprop) derivative, as a function of h, for a small
   tanh network (3-4-1) with a squared-error loss, in float64 (solid) and
   float32 (dashed). Each curve is the median over the 12 first-layer weights.
   Truncation error falls with h (slopes 1 and 2), rounding error grows as
   eps/h; the sum makes a V."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")
rng = np.random.default_rng(3)
X = rng.normal(size=(8, 3)); Y = rng.normal(size=(8, 1))
W1 = rng.normal(size=(4, 3)); b1 = rng.normal(size=4) * 0.1
W2 = rng.normal(size=(1, 4)); b2 = np.zeros(1)


def loss(W1, b1, W2, b2, X, Y):
    H = np.tanh(X @ W1.T + b1)
    return 0.5 * np.sum((H @ W2.T + b2 - Y) ** 2) / X.shape[0]


A = X @ W1.T + b1; H = np.tanh(A); D2 = (H @ W2.T + b2 - Y) / X.shape[0]
G = ((D2 @ W2) * (1 - H**2)).T @ X        # exact gradient wrt W1 (backprop)


def curves(dt, hs):
    args = [a.astype(dt) for a in (W1, b1, W2, b2, X, Y)]
    L0 = loss(*args)
    F, C = [], []
    for h in hs:
        fe, ce = [], []
        for idx in np.ndindex(W1.shape):
            Wp = args[0].copy(); Wp[idx] += dt(h)
            Wm = args[0].copy(); Wm[idx] -= dt(h)
            hh = float(Wp[idx]) - float(args[0][idx])     # step actually representable
            Lp = loss(Wp, *args[1:]); Lm = loss(Wm, *args[1:])
            g = G[idx]
            fe.append(abs(float(Lp - L0) / hh - g) / abs(g))
            ce.append(abs(float(Lp - Lm) / (float(Wp[idx]) - float(Wm[idx])) - g) / abs(g))
        F.append(np.median(fe)); C.append(np.median(ce))
    return np.maximum(F, 1e-16), np.maximum(C, 1e-16)


h64 = np.logspace(-12.5, -0.5, 90)
h32 = np.logspace(-5.5, -0.5, 50)
f64, c64 = curves(np.float64, h64)
f32, c32 = curves(np.float32, h32)

fig, ax = lm.figure("text", aspect=0.62)
ax.loglog(h64, f64, color=lm.CORAL, lw=1.5)
ax.loglog(h64, c64, color=lm.ACCENT, lw=1.7)
ax.loglog(h32, f32, color=lm.CORAL, lw=1.1, ls=(0, (3, 2)))
ax.loglog(h32, c32, color=lm.ACCENT, lw=1.1, ls=(0, (3, 2)))
ax.set_xlabel(r"step $h$")
ax.set_ylabel("relative error (median)")
ax.set_ylim(1e-12, 1)
ax.set_xlim(2e-13, 0.5)
ax.text(2e-4, 1.2e-5, "one-sided", color=lm.CORAL, fontsize=8.5, ha="right")
ax.text(2.5e-3, 1.5e-7, "centred", color=lm.ACCENT, fontsize=8.5, ha="left")
ax.text(4e-13, 1.5e-1, "solid: float64 (double precision)", fontsize=7.5, color=lm.INK, ha="left")
ax.text(3e-6, 1.0e-0, "dashed:\nfloat32", fontsize=7.5, color=lm.INK, ha="right", va="top")
i = np.argmin(c64); j = np.argmin(f64)
lm.annotate(ax, f"best centred:\n$h\\approx 10^{{{int(np.round(np.log10(h64[i])))}}}$",
            xy=(h64[i], c64[i]), xytext=(3e-9, 2e-12), color=lm.ACCENT)
lm.annotate(ax, f"best one-sided:\n$h\\approx 10^{{{int(np.round(np.log10(h64[j])))}}}$",
            xy=(h64[j], f64[j]), xytext=(4e-12, 1e-10), color=lm.CORAL)
ax.text(1.5e-11, 2e-7, "rounding\nerror wins", fontsize=7.5, color=lm.GRAY, ha="center")
ax.text(2e-2, 1e-11, "truncation\nerror wins", fontsize=7.5, color=lm.GRAY, ha="center")
# slope guides (offset below the curves)
k1 = f64[np.argmin(abs(h64 - 1e-4))] / 12
xs = np.array([1e-4, 1e-2]); ax.loglog(xs, k1 * (xs / 1e-4), color=lm.GRAY, lw=0.6)
ax.text(1.3e-3, k1 * 3, "slope 1", fontsize=7, color=lm.GRAY, ha="left", va="top")
k2 = c64[np.argmin(abs(h64 - 1e-4))] / 12
xs = np.array([1e-4, 1e-2]); ax.loglog(xs, k2 * (xs / 1e-4) ** 2, color=lm.GRAY, lw=0.6)
ax.text(1.3e-3, k2 * 30, "slope 2", fontsize=7, color=lm.GRAY, ha="left", va="top")
print("best cen h", h64[i], c64[i], "best fwd h", h64[j], f64[j], "f32 best cen", h32[np.argmin(c32)], c32.min(),
      "f32 best fwd", h32[np.argmin(f32)], f32.min())
lm.save(fig, __file__, "ch03_gradcheck")
