"""Chapter 4: calibration (reliability diagrams).
Synthetic data (seeded): y in {0,1} equally likely; a hidden score
s = +-0.5 + N(0, 1) (sign by class); six features x_j = s + 0.5 N(0, 1).
Given the class, the six features are strongly correlated (they share s), which
breaks naive Bayes's independence assumption. We fit, on 2000 training points:
  - Gaussian naive Bayes (per-class mean and variance for each feature),
  - logistic regression (gradient descent on mean cross-entropy),
  - naive Bayes followed by Platt scaling (a 1D logistic regression on NB's
    log-odds, fitted on a separate 1000-point calibration set),
and draw reliability diagrams on 50,000 fresh test points.
Figure: ch04_calibration."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")
D = 6


def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))


def make(n, rng):
    y = rng.integers(0, 2, n)
    s = np.where(y == 1, 0.5, -0.5) + rng.standard_normal(n)
    X = s[:, None] + 0.5 * rng.standard_normal((n, D))
    return X, y


def fit_lr(X, y, steps=4000, eta=0.5):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        w -= eta * X.T @ (p - y) / len(y)
        b -= eta * np.mean(p - y)
    return w, b


def nb_logodds(X, params):
    mu0, v0, mu1, v1, prior = params
    l1 = -0.5 * ((X - mu1) ** 2 / v1 + np.log(2 * np.pi * v1)).sum(1)
    l0 = -0.5 * ((X - mu0) ** 2 / v0 + np.log(2 * np.pi * v0)).sum(1)
    return l1 - l0 + np.log(prior / (1 - prior))


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    mp, fy, cnt = [], [], []
    for k in range(bins):
        m = idx == k
        if m.sum() >= 30:
            mp.append(p[m].mean()); fy.append(y[m].mean()); cnt.append(m.sum())
    ece = sum(c * abs(a - b) for a, b, c in zip(mp, fy, cnt)) / len(p)
    return np.array(mp), np.array(fy), ece


def fig_calibration():
    rng = np.random.default_rng(7)
    Xtr, ytr = make(2000, rng)
    Xcal, ycal = make(1000, rng)
    Xte, yte = make(50000, rng)
    params = (Xtr[ytr == 0].mean(0), Xtr[ytr == 0].var(0), Xtr[ytr == 1].mean(0), Xtr[ytr == 1].var(0),
              ytr.mean())
    p_nb = sigmoid(nb_logodds(Xte, params))
    w, b = fit_lr(Xtr, ytr)
    p_lr = sigmoid(Xte @ w + b)
    a_cal = nb_logodds(Xcal, params)[:, None]
    wc, bc = fit_lr(a_cal, ycal, steps=40000, eta=0.05)   # log-odds are large: small steps
    p_pl = sigmoid(nb_logodds(Xte, params) * wc[0] + bc)
    print("Platt: scale", wc, "shift", bc)
    for name, p in (("NB", p_nb), ("LR", p_lr), ("NB+Platt", p_pl)):
        acc = ((p > 0.5) == yte).mean()
        ll = -np.mean(yte * np.log(np.clip(p, 1e-12, 1)) + (1 - yte) * np.log(np.clip(1 - p, 1e-12, 1)))
        print(f"{name:9s} acc {acc:.3f}  test CE {ll:.3f}  ECE {reliability(p, yte)[2]:.3f}")

    fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.0), sharex=True,
                            gridspec_kw=dict(height_ratios=[3, 1], hspace=0.12, wspace=0.2))
    panels = (("(a) naive Bayes", p_nb, lm.BLUE), ("(b) logistic regression", p_lr, lm.ACCENT),
              ("(c) naive Bayes + Platt scaling", p_pl, lm.GREEN))
    for j, (title, p, col) in enumerate(panels):
        ax = axs[0, j]
        mp, fy, ece = reliability(p, yte)
        ax.plot([0, 1], [0, 1], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
        ax.plot(mp, fy, color=col, lw=1.6, marker="o", ms=3.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("auto")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_yticks([0, 0.5, 1])
        if j == 0:
            ax.set_ylabel("fraction that\nwere class 1")
        else:
            ax.set_yticklabels([])
        hx = axs[1, j]
        hx.hist(p, bins=40, range=(0, 1), color=col, alpha=0.75)
        hx.set_yticks([])
        hx.spines["left"].set_visible(False)
        hx.set_xlabel("predicted $p(y{=}1 \\mid \\mathbf{x})$")
        hx.set_xticks([0, 0.5, 1]); hx.set_xticklabels(["0", "0.5", "1"])
    mp, fy, _ = reliability(p_nb, yte)       # annotate the end bins with their computed values
    lm.annotate(axs[0, 0], f"says ${{>}}90\\%$;\nonly {100 * fy[-1]:.0f}% are", (mp[-1], fy[-1]), (0.3, 0.84),
                color="#555555")
    lm.annotate(axs[0, 0], f"says ${{<}}10\\%$;\nyet {100 * fy[0]:.0f}% are", (mp[0], fy[0]), (0.3, 0.06),
                color="#555555")
    axs[0, 1].text(0.97, 0.05, "on the diagonal:\n70% means 70%", fontsize=7.5, ha="right", color="#555555")
    axs[1, 0].text(0.5, 0.75, "piles up at 0 and 1", transform=axs[1, 0].transAxes, ha="center",
                   fontsize=7, color="#555555")
    lm.save(fig, __file__, "ch04_calibration")


if __name__ == "__main__":
    fig_calibration()
