"""Chapter 4: three ways to differentiate the iterated logistic map
l_{k+1} = 4 l_k (1 - l_k), l_0 = x, a standard example from the
automatic-differentiation literature.
 - ch04_swell: (a) size (number of arithmetic operations, sympy count_ops)
   of l_n written out as a formula and of its symbolic derivative dl_n/dx,
   against the operation count of the program that computes l_n (3 per step)
   and of reverse mode (forward + backward, 8 per step: 3 forward, 5 backward).
   (b) relative error of dl_n/dx at x = 0.2 computed in float64 by reverse mode
   (a scalar autodiff engine identical to the chapter's) and by centred finite
   differences with a fixed step h = 1e-5 and with the best step chosen in
   hindsight from a grid, against the exact value from 200-digit arithmetic."""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import sympy as sp
import mpmath as mp
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

lm.setup(accent="283593")


# --- a minimal reverse-mode engine (same rules as the chapter's Value) -----
class V:
    def __init__(s, d, par=(), bw=None):
        s.d, s.g, s.par, s.bw = d, 0.0, par, bw
    def __mul__(s, o):
        o = o if isinstance(o, V) else V(o)
        out = V(s.d * o.d, (s, o))
        def bw():
            s.g += o.d * out.g; o.g += s.d * out.g
        out.bw = bw; return out
    __rmul__ = __mul__
    def __rsub__(s, c):          # c - s
        out = V(c - s.d, (s,))
        def bw():
            s.g -= out.g
        out.bw = bw; return out


def grad(x0, n):
    x = V(x0); l = x; order = []
    for _ in range(n):
        u = 1 - l; v = 4 * l; l = v * u; order += [u, v, l]
    l.g = 1.0
    for node in reversed(order):
        node.bw()
    return x.g


def lmap(x, n):
    for _ in range(n):
        x = 4 * x * (1 - x)
    return x


mp.mp.dps = 200
def exact(x, n):
    x = mp.mpf(x); d = mp.mpf(1)
    for _ in range(n):
        d = 4 * (1 - 2 * x) * d; x = 4 * x * (1 - x)
    return float(d)


# (a) sizes
xs = sp.Symbol("x"); l = xs
ns_a, f_size, d_size = [], [], []
for n in range(1, 9):
    l = 4 * l * (1 - l)
    ns_a.append(n); f_size.append(sp.count_ops(l)); d_size.append(sp.count_ops(sp.diff(l, xs)))
ns_a = np.array(ns_a)
print("formula", f_size); print("derivative", d_size)

# (b) accuracy
x0 = 0.2
ns_b = np.arange(1, 31)
hs = 10.0 ** np.arange(-1, -15.01, -0.25)
e_ad, e_fd, e_best = [], [], []
for n in ns_b:
    ex = exact(x0, n)
    e_ad.append(abs(grad(x0, n) - ex) / abs(ex))
    fd = lambda h: (lmap(x0 + h, n) - lmap(x0 - h, n)) / (2 * h)
    e_fd.append(abs(fd(1e-5) - ex) / abs(ex))
    e_best.append(min(abs(fd(h) - ex) / abs(ex) for h in hs))
e_ad = np.maximum(e_ad, 1e-16); e_fd = np.array(e_fd); e_best = np.maximum(e_best, 1e-16)
print("ad", e_ad[[4, 9, 19, 29]], "fd", e_fd[[4, 9, 19, 29]], "best", e_best[[4, 9, 19, 29]])

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.35))
ax1 = fig.add_axes([0.11, 0.17, 0.32, 0.72]); ax2 = fig.add_axes([0.70, 0.17, 0.29, 0.72])
ax1.semilogy(ns_a, d_size, "o-", color=lm.CORAL, ms=3.2, lw=1.5)
ax1.semilogy(ns_a, f_size, "o-", color=lm.GOLD, ms=3.2, lw=1.5)
ax1.semilogy(ns_a, 8 * ns_a, "o-", color=lm.ACCENT, ms=3.2, lw=1.5)
ax1.semilogy(ns_a, 3 * ns_a, "o-", color=lm.GRAY, ms=2.6, lw=1.0)
for y, txt, c in [(d_size[-1], "symbolic\nderivative", lm.CORAL), (f_size[-1], r"$l_n$ written" + "\nas a formula", lm.GOLD),
                  (8 * ns_a[-1], "reverse mode", lm.ACCENT), (3 * ns_a[-1], "the program", lm.GRAY)]:
    ax1.text(8.45, y, txt, color=c, fontsize=7.5, ha="left", va="center")
ax1.set_xlabel(r"steps $n$")
ax1.set_ylabel("arithmetic operations")
ax1.set_xticks([1, 2, 4, 6, 8]); ax1.set_xlim(0.6, 8.3)
ax1.set_title("(a) size", fontsize=8.5, loc="left")

ax2.semilogy(ns_b, e_fd, color=lm.CORAL, lw=1.4)
ax2.semilogy(ns_b, e_best, color=lm.CORAL, lw=1.0, ls=(0, (3, 2)))
ax2.semilogy(ns_b, e_ad, color=lm.ACCENT, lw=1.7)
ax2.text(15, 3.0, r"finite differences, $h=10^{-5}$", color=lm.CORAL, fontsize=7.5, ha="center")
ax2.text(30, 3e-4, "finite differences,\nbest $h$ in hindsight", color=lm.CORAL, fontsize=7.5, ha="right", va="center")
ax2.text(29.5, 1e-14, "reverse mode", color=lm.ACCENT, fontsize=7.5, ha="right")
ax2.set_ylim(1e-17, 30); ax2.set_xlim(0, 30.5); ax2.set_xticks([1, 10, 20, 30])
ax2.yaxis.set_major_locator(FixedLocator([1e-16, 1e-12, 1e-8, 1e-4, 1]))
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r"steps $n$")
ax2.set_ylabel("relative error")
ax2.set_title("(b) accuracy", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch04_swell")
