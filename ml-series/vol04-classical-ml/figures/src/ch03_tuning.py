"""Chapter 3, Sections 5-6: choosing the penalty honestly.
(1) ch03_cv: 5-fold cross-validation for a ridge-regularised degree-12
    polynomial on 30 synthetic points; per-fold curves, their mean with a
    +-1 standard-error band, the training error, and the true expected test
    error (known here only because the data are synthetic).
(2) ch03_early: early stopping. Gradient descent from w = 0 on the squared
    error of a degree-9 polynomial fitted to Chapter 2's ten points.
    (a) training / validation / true test error versus step t; (b) the
    'filter factors' of gradient descent after t steps versus those of ridge
    with lambda = 1/(2 eta t), as functions of the eigenvalue kappa of Phi^T Phi.
Iterates are computed with the exact closed form (checked against a direct
loop of 3000 steps) because the slowest directions need ~1e9 steps.
Synthetic data: y = sin(2 pi x) + N(0, 0.2^2), seeded RNGs."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="A93226")
SIG = 0.2
f_true = lambda x: np.sin(2 * np.pi * x)
xg = np.linspace(0, 1, 20001)


def vander(x, M):
    return np.vander(2 * x - 1, M + 1, increasing=True)


def ch02_data():
    rng2 = np.random.default_rng(3)
    N = 10
    x = np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)
    return x, f_true(x) + rng2.normal(0, SIG, N)


def ridge(x, y, M, lam):
    V = vander(x, M)
    P = np.eye(M + 1); P[0, 0] = 0.0
    return np.linalg.solve(V.T @ V + lam * P, V.T @ y)


def fig_cv(M=12, N=30, K=5, seed=4):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, N)); y = f_true(x) + rng.normal(0, SIG, N)
    folds = np.array_split(rng.permutation(N), K)
    lams = np.logspace(-9, 1.5, 85)
    CV = np.zeros((K, lams.size)); TE = np.zeros(lams.size); TR = np.zeros(lams.size)
    for j, lam in enumerate(lams):
        for k, fo in enumerate(folds):
            keep = np.ones(N, bool); keep[fo] = False
            w = ridge(x[keep], y[keep], M, lam)
            CV[k, j] = np.mean((vander(x[fo], M) @ w - y[fo]) ** 2)
        w = ridge(x, y, M, lam)
        TE[j] = np.mean((vander(xg, M) @ w - f_true(xg)) ** 2) + SIG ** 2
        TR[j] = np.mean((vander(x, M) @ w - y) ** 2)
    cv = CV.mean(0); se = CV.std(0, ddof=1) / np.sqrt(K)
    jb = int(np.argmin(cv)); jt = int(np.argmin(TE))
    j1 = max(j for j in range(lams.size) if cv[j] <= cv[jb] + se[jb])
    print(f"CV: best lambda {lams[jb]:.2e} (CV {cv[jb]:.4f}, true test there {TE[jb]:.4f}); "
          f"1-SE lambda {lams[j1]:.2e} (test {TE[j1]:.4f}); truly best {lams[jt]:.2e} (test {TE[jt]:.4f}); "
          f"lambda->0: CV {cv[0]:.2f}, test {TE[0]:.3f}")
    fig, ax = lm.figure("text", aspect=0.62)
    for k in range(K):
        ax.plot(lams, CV[k], color=lm.ACCENT, lw=0.6, alpha=0.35)
    ax.fill_between(lams, np.maximum(cv - se, 1e-4), cv + se, color=lm.ACCENT, alpha=0.12, lw=0)
    ax.plot(lams, cv, color=lm.ACCENT, lw=2.0)
    ax.plot(lams, TE, color=lm.INK, lw=1.2, ls=(0, (4, 2)))
    ax.plot(lams, TR, color=lm.BLUE, lw=1.6)
    ax.plot([lams[jb]], [cv[jb]], "o", color=lm.ACCENT, ms=5, mec="white", mew=0.7, zorder=6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lams[0], lams[-1]); ax.set_ylim(5e-3, 2e3)
    ax.set_xlabel(r"penalty strength $\lambda$"); ax.set_ylabel("mean squared error")
    lm.annotate(ax, "cross-validation\nchooses this $\\lambda$", xy=(lams[jb], cv[jb]),
                xytext=(1e-5, 0.007), color=lm.ACCENT)
    ax.text(2e-6, 300, "5-fold CV error\n(bold: average of the folds;\nthin: each fold; band: $\\pm 1$ SE)", color=lm.ACCENT, fontsize=7.8, va="top")
    jd = int(np.searchsorted(lams, 1e-6))
    lm.annotate(ax, "true test error\n(dashed)", xy=(lams[jd], TE[jd]), xytext=(2e-3, 3.0), color=lm.INK)
    ax.text(1.5e-9, 0.009, "training error", color=lm.BLUE, fontsize=8)
    fig.tight_layout()
    lm.save(fig, __file__, "ch03_cv")


def fig_early(M=9):
    x, y = ch02_data()
    rv = np.random.default_rng(21)
    xv = rv.uniform(0, 1, 10); yv = f_true(xv) + rv.normal(0, SIG, 10)   # validation set
    Phi = vander(x, M); A = Phi.T @ Phi
    s, Q = np.linalg.eigh(A)
    wls = np.linalg.lstsq(Phi, y, rcond=None)[0]
    eta = 0.03                                   # 2*eta*s_max = 0.84 < 2: stable
    assert 2 * eta * s.max() < 2

    def w_at(t):
        return Q @ ((1 - (1 - 2 * eta * s) ** t) * (Q.T @ wls))

    # check the closed form against a direct loop
    w = np.zeros(M + 1)
    for _ in range(3000):
        w = w - eta * 2 * Phi.T @ (Phi @ w - y)
    assert np.allclose(w, w_at(3000), atol=1e-8), np.abs(w - w_at(3000)).max()
    ts = np.unique(np.round(np.logspace(0, 9.5, 300)).astype(np.int64))
    TR, VA, TE, NW = [], [], [], []
    for t in ts:
        w = w_at(float(t))
        TR.append(np.mean((Phi @ w - y) ** 2)); VA.append(np.mean((vander(xv, M) @ w - yv) ** 2))
        TE.append(np.mean((vander(xg, M) @ w - f_true(xg)) ** 2) + SIG ** 2); NW.append(np.linalg.norm(w))
    TR, VA, TE, NW = map(np.array, (TR, VA, TE, NW))
    jv = int(np.argmin(VA))
    print(f"early stopping: eta {eta}, eigenvalues of Phi^T Phi from {s.min():.2e} to {s.max():.2f}")
    print(f"  best validation at t = {ts[jv]} (val {VA[jv]:.4f}, true test {TE[jv]:.4f}, |w| {NW[jv]:.2f});"
          f" min true test {TE.min():.4f} at t = {ts[np.argmin(TE)]}; final test {TE[-1]:.4f}, |w| {NW[-1]:.2f}")
    for t in (10, 100, 1000, 10**4, 10**6, 10**9):
        w = w_at(float(t)); print(f"  t = {t:>10}: train {np.mean((Phi @ w - y) ** 2):.4f}  "
                                 f"test {np.mean((vander(xg, M) @ w - f_true(xg)) ** 2) + SIG ** 2:.4f}  |w| {np.linalg.norm(w):.2f}")
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    ax.plot(ts, TE, color=lm.INK, lw=1.1, ls=(0, (4, 2)))
    ax.plot(ts, VA, color=lm.CORAL, lw=1.8)
    ax.plot(ts, np.maximum(TR, 1e-6), color=lm.BLUE, lw=1.8)
    ax.axvline(ts[jv], color=lm.CORAL, lw=0.8, ls=(0, (2, 2)))
    ax.plot([ts[jv]], [VA[jv]], "o", color=lm.CORAL, ms=4.5, mec="white", mew=0.6, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, ts[-1]); ax.set_ylim(1e-4, 3.0)
    ax.set_xlabel("gradient-descent step $t$"); ax.set_ylabel("mean squared error")
    ax.text(ts[jv] * 1.4, 1.4, f"stop here ($t = {ts[jv]}$)", color=lm.CORAL, fontsize=7.8, va="center", ha="left")
    ax.text(3e8, 1.4, "validation", color=lm.CORAL, fontsize=8, ha="center")
    ax.text(1e7, 0.045, "true test\n(dashed)", color=lm.INK, fontsize=7.5, ha="center")
    ax.text(3, 2.3e-3, "training", color=lm.BLUE, fontsize=8)
    ax.set_title("(a) error during training", loc="left", fontsize=9)
    ax = axs[1]
    sg = np.logspace(-8, 2, 600)
    cols = [lm.GOLD, lm.ACCENT, lm.PURPLE]
    for t, c in zip([10, 10**2, 10**3], cols):
        lam = 1 / (2 * eta * t)
        ax.plot(sg, 1 - np.clip(1 - 2 * eta * sg, 0, None) ** t, color=c, lw=1.8)
        ax.plot(sg, sg / (sg + lam), color=c, lw=1.1, ls=(0, (3, 2)))
        xm = lam * 0.9
        ax.text(xm, 1.06, f"$10^{{{int(round(np.log10(t)))}}}$", color=c, fontsize=7.8, ha="center")
    ax.text(2e-4, 1.06, "steps $t$:", color="#444", fontsize=7.8, ha="right")
    ax.plot(s, np.full_like(s, -0.06), "|", color=lm.INK, ms=6, mew=1.0, clip_on=False)
    ax.text(1.2e-8, 0.03, "ticks: the ten eigenvalues\nof $\\mathbf{\\Phi}^{\\mathsf{T}}\\mathbf{\\Phi}$", fontsize=7, color="#555", va="bottom")
    ax.set_xscale("log"); ax.set_xlim(sg[0], sg[-1]); ax.set_ylim(-0.1, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"eigenvalue $\kappa_i$ of $\mathbf{\Phi}^{\mathsf{T}}\mathbf{\Phi}$ (curvature)")
    ax.set_ylabel("fraction of $\\hat c_i$ learned")
    ax.text(1.2e-8, 0.92, "solid: gradient descent\nafter $t$ steps\ndashed: ridge with\n$\\lambda = 1/(2\\eta t)$", fontsize=7.5, color="#444", va="top")
    ax.set_title("(b) early stopping $\\approx$ ridge", loc="left", fontsize=9)
    fig.tight_layout(w_pad=1.2)
    lm.save(fig, __file__, "ch03_early")


if __name__ == "__main__":
    fig_cv()
    fig_early()
