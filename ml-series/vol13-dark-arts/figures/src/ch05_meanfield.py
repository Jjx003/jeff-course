"""Mean-field signal propagation in deep random tanh networks (Poole et al. 2016;
Schoenholz et al. 2017), plus a small trainability experiment in JAX.

Helpers only (imported by ch05_orderchaos.py and ch05_trainable.py)."""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

_z, _w = hermegauss(81)
_w = _w / _w.sum()
_Z1, _Z2 = np.meshgrid(_z, _z, indexing="ij")
_W2 = np.outer(_w, _w)
phi = np.tanh


def dphi(u):
    return 1.0 / np.cosh(u) ** 2


def qstar(sw2, sb2, iters=400):
    """Fixed point of the length map q <- sw2 E[phi(sqrt(q) z)^2] + sb2."""
    q = 1.0
    for _ in range(iters):
        q = sw2 * np.sum(_w * phi(np.sqrt(q) * _z) ** 2) + sb2
    return q


def cmap(c, sw2, sb2, q):
    """Correlation map: correlation of two inputs one layer later (at length q)."""
    u1 = np.sqrt(q) * _Z1
    u2 = np.sqrt(q) * (c * _Z1 + np.sqrt(max(1 - c * c, 0.0)) * _Z2)
    return (sw2 * np.sum(_W2 * phi(u1) * phi(u2)) + sb2) / q


def chi1(sw2, sb2):
    q = qstar(sw2, sb2)
    return sw2 * np.sum(_w * dphi(np.sqrt(q) * _z) ** 2)


def cstar(sw2, sb2):
    """Stable fixed point of the correlation map: 1 in the ordered phase,
    otherwise the root of cmap(c) - c in (0, 1), found by bisection."""
    if chi1(sw2, sb2) <= 1:
        return 1.0
    q = qstar(sw2, sb2)
    lo, hi = 0.0, 1 - 1e-6
    for _ in range(50):
        m = (lo + hi) / 2
        if cmap(m, sw2, sb2, q) - m > 0:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def chi_c(sw2, sb2):
    """Slope of the correlation map at its stable fixed point c*."""
    q = qstar(sw2, sb2)
    c = cstar(sw2, sb2)
    u1 = np.sqrt(q) * _Z1
    u2 = np.sqrt(q) * (c * _Z1 + np.sqrt(max(1 - c * c, 0.0)) * _Z2)
    return sw2 * np.sum(_W2 * dphi(u1) * dphi(u2))


def depth_scale(sw2, sb2):
    """xi_c = -1 / ln chi_c  (Schoenholz et al. 2017)."""
    x = chi_c(sw2, sb2)
    return -1.0 / np.log(x) if x < 1 else np.inf


def critical_sw2(sb2):
    lo, hi = 0.3, 6.0
    for _ in range(50):
        m = (lo + hi) / 2
        if chi1(m, sb2) < 1:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2
