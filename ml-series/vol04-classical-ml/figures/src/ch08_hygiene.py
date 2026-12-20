"""Chapter 8: leakage and distribution shift.
ch08_leakage: pure-noise features, random labels; pick the 10 features most
  correlated with the label, then 5-fold CV a nearest-class-mean classifier.
  Selection outside the folds (leaky) vs inside each fold (honest). Seeded.
ch08_covshift: covariate shift. Source inputs ~ N(0.5, 0.5^2), target inputs
  ~ N(1.5, 0.3^2); truth y = -x + x^3 + noise; a straight line fitted by
  least squares, unweighted vs importance-weighted (w = p_t/p_s, known).
  (After the classic example of Shimodaira, 2000.)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="A93226")


def centroid_acc(Xtr, ytr, Xte, yte):
    m0, m1 = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
    pred = (((Xte - m1) ** 2).sum(1) < ((Xte - m0) ** 2).sum(1)).astype(int)
    return (pred == yte).mean()


def top_k(X, y, k):
    Xc = X - X.mean(0); yc = y - y.mean()
    r = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(r)[-k:]


def cv(X, y, k, leaky, rng, K=5):
    n = len(y); folds = np.array_split(rng.permutation(n), K)
    sel_all = top_k(X, y, k) if leaky else None
    accs = []
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        sel = sel_all if leaky else top_k(X[tr], y[tr], k)
        accs.append(centroid_acc(X[tr][:, sel], y[tr], X[f][:, sel], y[f]))
    return np.mean(accs)


def fig_leakage():
    rng = np.random.default_rng(5)
    n, k, reps = 60, 10, 40
    Ps = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    res = {True: [], False: []}
    for P in Ps:
        r = {True: [], False: []}
        for _ in range(reps):
            y = np.repeat([0, 1], n // 2); X = rng.normal(size=(n, P))
            for leaky in (True, False):
                r[leaky].append(cv(X, y, k, leaky, rng))
        for leaky in (True, False):
            res[leaky].append(r[leaky])
    for leaky in (True, False):
        res[leaky] = np.array(res[leaky])
    print("leaky mean:", np.round(res[True].mean(1), 3))
    print("honest mean:", np.round(res[False].mean(1), 3))
    fig, ax = lm.figure("text", aspect=0.55)
    for leaky, c, lab, yl in [(True, lm.ACCENT, "select features using all data,\nthen cross-validate", 0.93),
                              (False, lm.BLUE, "select inside each fold", 0.585)]:
        m = res[leaky].mean(1); lo, hi = np.percentile(res[leaky], [10, 90], axis=1)
        ax.fill_between(Ps, lo, hi, color=c, alpha=0.13, lw=0)
        ax.plot(Ps, m, "o-", color=c, ms=3, lw=1.6)
    ax.axhline(0.5, color=lm.INK, lw=0.7, ls=":")
    ax.text(11, 0.315, "dotted line: the true accuracy of any classifier here is 50%", fontsize=7.5,
            color="#555555", va="bottom")
    ax.text(160, 0.93, "select the 10 best features\nusing all the data, then CV", color=lm.ACCENT,
            fontsize=8, ha="right", va="center")
    ax.text(10000, 0.6, "select inside each fold", color=lm.BLUE, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.set_ylim(0.3, 1.0)
    ax.set_yticks([0.3, 0.5, 0.7, 0.9]); ax.set_yticklabels(["30%", "50%", "70%", "90%"])
    ax.set_xlabel("number of candidate features (all pure noise)")
    ax.set_ylabel("cross-validated accuracy")
    lm.save(fig, __file__, "ch08_leakage")


def fig_covshift():
    rng = np.random.default_rng(4)
    f = lambda x: -x + x ** 3
    ms, ss, mt, st = 0.5, 0.5, 1.5, 0.3
    n = 150
    x = rng.normal(ms, ss, n); y = f(x) + rng.normal(0, 0.3, n)
    w = norm.pdf(x, mt, st) / norm.pdf(x, ms, ss)
    A = np.c_[np.ones(n), x]
    b_u = np.linalg.lstsq(A, y, rcond=None)[0]
    W = np.sqrt(w)
    b_w = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]
    xt = rng.normal(mt, st, 20000); yt = f(xt) + rng.normal(0, 0.3, 20000)
    mse = lambda b: ((b[0] + b[1] * xt - yt) ** 2).mean()
    xs_ = rng.normal(ms, ss, 20000); ys_ = f(xs_) + rng.normal(0, 0.3, 20000)
    mse_s = lambda b: ((b[0] + b[1] * xs_ - ys_) ** 2).mean()
    ess = w.sum() ** 2 / (w ** 2).sum()
    print("target MSE unweighted %.3f weighted %.3f; source MSE %.3f %.3f; ESS %.1f of %d"
          % (mse(b_u), mse(b_w), mse_s(b_u), mse_s(b_w), ess, n))

    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                            gridspec_kw=dict(width_ratios=[0.85, 1.25], wspace=0.22))
    g = np.linspace(-1.0, 2.6, 500)
    ax = axs[0]
    ax.fill_between(g, norm.pdf(g, ms, ss), color=lm.BLUE, alpha=0.2, lw=0)
    ax.plot(g, norm.pdf(g, ms, ss), color=lm.BLUE, lw=1.3)
    ax.fill_between(g, norm.pdf(g, mt, st), color=lm.CORAL, alpha=0.2, lw=0)
    ax.plot(g, norm.pdf(g, mt, st), color=lm.CORAL, lw=1.3)
    ax.text(-0.4, 0.92, "training inputs\n$p_{\\mathrm{train}}(x)$", color=lm.BLUE, fontsize=7.8, ha="center")
    ax.text(1.8, 1.4, "deployment inputs\n$p_{\\mathrm{deploy}}(x)$", color=lm.CORAL, fontsize=7.8, ha="center")
    ax.set_yticks([]); ax.set_ylim(0, 1.6); ax.set_xlim(-1.0, 2.6)
    ax.set_xlabel("$x$"); ax.set_ylabel("density")
    ax.set_title("(a) where the inputs come from", fontsize=8.5, loc="left")
    ax = axs[1]
    ax.plot(g, f(g), color=lm.GRAY, lw=1.1, ls=(0, (4, 2)))
    sz = 6 + 40 * w / w.max()
    ax.scatter(x, y, s=sz, color=lm.BLUE, alpha=0.55, lw=0, zorder=3)
    ax.plot(g, b_u[0] + b_u[1] * g, color=lm.BLUE, lw=1.7)
    ax.plot(g, b_w[0] + b_w[1] * g, color=lm.CORAL, lw=1.9)
    ax.axvspan(mt - 2 * st, mt + 2 * st, color=lm.CORAL, alpha=0.06, lw=0)
    ax.text(2.08, 9.4, "truth", color="#666666", fontsize=7.8, ha="right")
    ax.text(2.58, 0.55, "ordinary fit", color=lm.BLUE, fontsize=8, ha="right", va="top")
    ax.text(2.6, 3.5, "importance-\nweighted fit", color=lm.CORAL, fontsize=8, ha="right", va="top")
    ax.text(-0.95, 7.6, "dot size $\\propto$ weight $w(x)$\nerror where deployed:\n"
            "ordinary %.2f, weighted %.2f" % (mse(b_u), mse(b_w)), fontsize=7.5, color=lm.INK, va="top")
    ax.set_ylim(-2.5, 10.5); ax.set_xlim(-1.0, 2.6)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title("(b) fitting a line to a curve", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_covshift")


if __name__ == "__main__":
    fig_leakage()
    fig_covshift()
