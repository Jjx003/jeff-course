"""Chapter 7 shared helpers (NumPy only, seeded, deterministic).

A labelled 2D toy dataset: three classes ("coral", "blue", "green"), each a
mixture of three small isotropic Gaussians.  Because a Gaussian mixture stays
a Gaussian mixture when Gaussian noise is added, every quantity a diffusion
model needs is available EXACTLY at every noise level:

  q(x_t | c), q(x_t), the class posterior q(c | x_t), and the ideal noise
  predictors eps*(x_t, t, c) = E[eps | x_t, c] and eps*(x_t, t) = E[eps | x_t]
  (Tweedie: eps* = -sqrt(1 - abar_t) * grad log q).

So the figures show what a *perfectly trained* conditional / unconditional
denoiser would do under guidance -- no approximation by a network.  The
schedule is the DDPM linear schedule of Chapter 5 (T = 1000).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

T = 1000
BETA = np.linspace(1e-4, 0.02, T)          # BETA[t-1] = beta_t
ALPHA = 1.0 - BETA
ABAR = np.cumprod(ALPHA)                    # ABAR[t-1] = alpha-bar_t


def abar(t):
    return 1.0 if t == 0 else float(ABAR[t - 1])


# ------------------------------------------------------------------ toy data
VAR = 0.045                                  # variance of every component
RADIUS = 0.8
_ang = np.deg2rad(90 + 40 * (np.arange(9) - 1))   # nine blobs on a ring, 40 deg apart
MEANS = RADIUS * np.stack([np.cos(_ang), np.sin(_ang)], 1)   # (9, 2)
LABELS = np.repeat(np.arange(3), 3)          # blobs 0-2 coral, 3-5 blue, 6-8 green
WEIGHTS = np.full(9, 1 / 9)                  # equal class and blob weights


def sample_data(n, rng, c=None):
    """Draw n clean points (and their labels); c restricts to one class."""
    idx = np.flatnonzero(LABELS == c) if c is not None else np.arange(9)
    k = rng.choice(idx, size=n)
    x = MEANS[k] + np.sqrt(VAR) * rng.standard_normal((n, 2))
    return x, LABELS[k], k


def _comp_logpdf(x, ab):
    """log N(x | sqrt(ab) m_k, (ab*VAR + 1 - ab) I) for every component: (n, 9)."""
    v = ab * VAR + 1 - ab
    d2 = ((x[:, None, :] - np.sqrt(ab) * MEANS[None]) ** 2).sum(-1)
    return -0.5 * d2 / v - np.log(2 * np.pi * v), v


def _resp(x, ab, mask):
    lp, v = _comp_logpdf(x, ab)
    lw = np.where(mask, np.log(WEIGHTS), -np.inf)[None, :] + lp
    lw -= lw.max(1, keepdims=True)
    r = np.exp(lw)
    return r / r.sum(1, keepdims=True), v


def score(x, t, c=None):
    """grad_x log q(x_t | c) (c=None: unconditional) at step t."""
    ab = abar(t)
    mask = np.ones(9, bool) if c is None else (LABELS == c)
    r, v = _resp(x, ab, mask)
    mu = r @ (np.sqrt(ab) * MEANS)
    return (mu - x) / v


def eps_star(x, t, c=None):
    """Ideal noise predictor E[eps | x_t (, c)] = -sqrt(1-abar) * score."""
    return -np.sqrt(1 - abar(t)) * score(x, t, c)


def class_posterior(x, t):
    """q(c | x_t) for c = 0, 1, 2: (n, 3)."""
    ab = abar(t)
    lp, _ = _comp_logpdf(x, ab)
    lw = np.log(WEIGHTS)[None] + lp
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    pc = np.stack([w[:, LABELS == c].sum(1) for c in range(3)], 1)
    return pc / pc.sum(1, keepdims=True)


def grad_log_classifier(x, t, c):
    """grad_x log q(c | x_t) = score(x|c) - score(x)  (Bayes)."""
    return score(x, t, c) - score(x, t)


def guided_sample(n, c, s, rng, x=None, t_start=T, keep=()):
    """DDPM ancestral sampling with classifier-free guidance of scale s:
    eps_tilde = eps(x, none) + s * (eps(x, c) - eps(x, none)).
    s = 0: unconditional; s = 1: plain conditional; c=None: unconditional."""
    x = rng.standard_normal((n, 2)) if x is None else x.copy()
    snaps = {}
    for t in range(t_start, 0, -1):
        if t in keep:
            snaps[t] = x.copy()
        e_u = eps_star(x, t)
        e = e_u if c is None else e_u + s * (eps_star(x, t, c) - e_u)
        b, ab = BETA[t - 1], abar(t)
        mean = (x - b / np.sqrt(1 - ab) * e) / np.sqrt(1 - b)
        x = mean + np.sqrt(b) * rng.standard_normal(x.shape) if t > 1 else mean
    snaps[0] = x.copy()
    return x, snaps


def blob_of(x):
    """Index of the nearest clean component (for diversity statistics)."""
    return np.argmin(((x[:, None, :] - MEANS[None]) ** 2).sum(-1), 1)
