"""Chapter 7 helpers (no figures of its own): k-means, EM for Gaussian
mixtures, covariance ellipses, colour blending by responsibility.
Imported by the other ch07_*.py scripts; running it directly does nothing."""
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.colors import to_rgb


def kmeans_history(X, C0, max_iter=50):
    """Lloyd's algorithm from initial centres C0.
    Returns list of dicts with 'C' (centres used), 'z' (assignment), 'J'
    after each assignment step, and 'J_upd' after each update step."""
    C = np.array(C0, float)
    hist = []
    for _ in range(max_iter):
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        z = d2.argmin(1)
        J = d2[np.arange(len(X)), z].sum()
        Cn = np.array([X[z == k].mean(0) if np.any(z == k) else C[k] for k in range(len(C))])
        Jn = ((X - Cn[z]) ** 2).sum()
        hist.append(dict(C=C.copy(), z=z, J=J, C_new=Cn.copy(), J_upd=Jn))
        if np.allclose(Cn, C):
            break
        C = Cn
    return hist


def kmeans(X, C0, max_iter=100):
    h = kmeans_history(X, C0, max_iter)
    return h[-1]["C_new"], h[-1]["z"], h[-1]["J_upd"]


def kmeanspp_init(X, K, rng):
    """k-means++ seeding (Arthur & Vassilvitskii 2007)."""
    C = [X[rng.integers(len(X))]]
    for _ in range(K - 1):
        d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C)


def log_gauss(X, mu, S):
    Si = np.linalg.inv(S)
    d = X - mu
    D = X.shape[-1]
    return (-0.5 * np.einsum("...i,ij,...j->...", d, Si, d)
            - 0.5 * np.log(np.linalg.det(S)) - 0.5 * D * np.log(2 * np.pi))


def logsumexp(A, axis):
    m = A.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(A - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def em_history(X, mu, S, pi, iters=100, reg=1e-6):
    """EM for a full-covariance Gaussian mixture.
    Returns list of dicts (parameters BEFORE each E-step, responsibilities
    computed from them, and the log-likelihood at those parameters)."""
    mu = np.array(mu, float); S = np.array(S, float); pi = np.array(pi, float)
    K, D = mu.shape
    hist = []
    for _ in range(iters):
        logp = np.stack([np.log(pi[k]) + log_gauss(X, mu[k], S[k]) for k in range(K)], 1)
        ll = logsumexp(logp, 1).sum()
        R = np.exp(logp - logsumexp(logp, 1)[:, None])
        hist.append(dict(mu=mu.copy(), S=S.copy(), pi=pi.copy(), R=R, ll=ll))
        Nk = R.sum(0)
        mu = (R.T @ X) / Nk[:, None]
        S = np.array([((R[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / Nk[k] + reg * np.eye(D)
                      for k in range(K)])
        pi = Nk / len(X)
    return hist


def ellipse(ax, mu, S, k, color, lw=1.0, ls="-", alpha=1.0, fill=False, zorder=4):
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    e = Ellipse(mu, 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=ang,
                fill=fill, edgecolor=color, facecolor=color if fill else "none",
                lw=lw, ls=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(e)


def blend(R, colors):
    """Mix colours by responsibility: rows of R are probability vectors."""
    C = np.array([to_rgb(c) for c in colors])
    return np.clip(R @ C, 0, 1)
