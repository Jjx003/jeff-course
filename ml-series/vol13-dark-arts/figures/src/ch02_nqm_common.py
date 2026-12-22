"""Noisy quadratic model (NQM) used by the ch02 figures.

L(theta) = sum_i h_i theta_i^2 / 2, minibatch gradient g_i = h_i theta_i + noise,
noise variance c_i / B.  Expected squared distance m_i = E[theta_i^2] obeys the
exact recursion m_i <- (1 - a h_i)^2 m_i + a^2 c_i / B for learning rate a.
"""
import numpy as np

K = 1000
h = 1.0 / np.arange(1, K + 1)   # curvatures from 1 down to 1e-3
c = h.copy()                    # gradient-noise variance, proportional to curvature
m0 = np.ones(K)                 # E[theta_i^2] at initialisation


def floor_m(a, B):
    """Stationary E[theta_i^2] at constant learning rate a."""
    return a * c / (B * h * (2 - a * h))


def loss_const(a, B, t):
    """Exact expected loss after t steps (t may be an array) at constant LR a."""
    t = np.atleast_1d(t)
    mi = floor_m(a, B)
    q = (1 - a * h)[None, :] ** (2 * t[:, None])
    return 0.5 * (h * (q * (m0 - mi) + mi)).sum(1)


def parts_const(a, B, T):
    """(unfinished descent, noise) parts of the loss after T steps at constant a."""
    q = (1 - a * h) ** (2 * T)
    return 0.5 * (h * q * m0).sum(), 0.5 * (h * (1 - q) * floor_m(a, B)).sum()


def loss_sched(lrs, B, mask=None):
    """Expected-loss curve for an arbitrary LR sequence (optionally restricted to a subset of directions)."""
    m = m0.copy()
    w = h if mask is None else h * mask
    out = [0.5 * (w * m).sum()]
    for a in lrs:
        m = (1 - a * h) ** 2 * m + a * a * c / B
        out.append(0.5 * (w * m).sum())
    return np.array(out)


def schedule(name, peak, T, cooldown=0.2):
    u = np.arange(T) / T
    if name == "constant":
        return np.full(T, peak)
    if name == "cosine":
        return peak * 0.5 * (1 + np.cos(np.pi * u))
    if name == "linear":
        return peak * (1 - u)
    if name == "wsd":
        return np.where(u < 1 - cooldown, peak, peak * (1 - (u - (1 - cooldown)) / cooldown))
    raise ValueError(name)
