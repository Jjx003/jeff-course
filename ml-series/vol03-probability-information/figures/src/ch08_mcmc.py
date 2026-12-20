"""Chapter 8: Markov chain Monte Carlo.
Figures:
  ch08_chain       the 3-state Metropolis chain with target (0.2, 0.3, 0.5):
                   (a) exact distribution after t steps from two starts;
                   (b) one walker's running visit fractions
  ch08_stepsize    random-walk Metropolis on the bimodal target of the
                   rejection figure, step sizes 0.1, 1.5, 15: traces and
                   histograms (5000 iterations, start x = 4)
  ch08_autocorr    autocorrelation of the three chains vs. lag, with ESS
  ch08_metro2d     Metropolis on a banana-shaped 2-D target: first 80
                   proposals (accepted/rejected) and 4000 samples
  ch08_gibbs       Gibbs sampling on a standard bivariate Gaussian with
                   correlation 0.6 and 0.97: the first 25 sweeps
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT

PI = np.array([0.2, 0.3, 0.5])
P3 = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        if i != j:
            P3[i, j] = 0.5 * min(1, PI[j] / PI[i])
    P3[i, i] = 1 - P3[i].sum()
NAMES = ["A", "B", "C"]
COLS = [lm.BLUE, lm.GOLD, lm.PURPLE]


def fig_chain():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4),
                                   gridspec_kw=dict(width_ratios=[1, 1.35]))
    T = 10
    for start, ls in [(0, "-"), (1, "--")]:
        d = np.zeros(3); d[start] = 1
        hist = [d]
        for t in range(T):
            d = d @ P3; hist.append(d)
        hist = np.array(hist)
        for j in range(3):
            ax1.plot(range(T + 1), hist[:, j], ls=ls, color=COLS[j], lw=1.4,
                     marker="o", ms=2.5)
        print("start", NAMES[start], hist[:6].round(4))
    for j in range(3):
        ax1.text(T + 0.3, PI[j], f"{NAMES[j]}: {PI[j]}", color=COLS[j], va="center", fontsize=7.6)
    ax1.set_xlim(0, T); ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("step $t$"); ax1.set_ylabel("$P(\\mathrm{state\\ at\\ step\\ }t)$")
    ax1.set_title("(a) start at A (solid) or B (dashed)", loc="left", fontsize=8.5)

    rng = np.random.default_rng(1)
    n = 3000
    s = 0; path = []
    for t in range(n):
        s = rng.choice(3, p=P3[s]); path.append(s)
    path = np.array(path)
    t = np.arange(1, n + 1)
    for j in range(3):
        frac = np.cumsum(path == j) / t
        ax2.plot(t, frac, color=COLS[j], lw=1.4)
        ax2.axhline(PI[j], color=COLS[j], lw=0.7, ls=":")
        print("frac", NAMES[j], frac[[9, 99, 999, -1]])
    ax2.set_xscale("log"); ax2.set_xlim(1, n); ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("steps taken (log scale)")
    ax2.set_ylabel("fraction of time in state")
    ax2.set_title("(b) one walker's visit fractions", loc="left", fontsize=8.5)
    # strip of the first 40 states
    ins = ax2.inset_axes([0.30, 0.73, 0.56, 0.2])
    ins.scatter(range(40), path[:40], c=[COLS[k] for k in path[:40]], s=6, lw=0)
    ins.plot(range(40), path[:40], color=lm.GRAY, lw=0.5)
    ins.set_yticks([0, 1, 2]); ins.set_yticklabels(NAMES, fontsize=7)
    ins.set_xticks([]); ins.set_ylim(-0.4, 2.4)
    for sp in ins.spines.values():
        sp.set_visible(False)
    ins.text(40.5, 1, "first 40\nsteps", fontsize=7, va="center", color=lm.INK)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch08_chain")


def ptilde(x):
    return 0.6 * np.exp(-(x + 1.2) ** 2 / (2 * 0.45 ** 2)) + np.exp(-(x - 1.3) ** 2 / (2 * 0.7 ** 2))


def metropolis(logp, x0, step, n, rng):
    x = x0; lp = logp(x); out = np.empty(n); acc = 0
    for i in range(n):
        y = x + step * rng.standard_normal()
        lq = logp(y)
        if np.log(rng.random()) < lq - lp:
            x, lp = y, lq; acc += 1
        out[i] = x
    return out, acc / n


def acf(x, maxlag):
    x = x - x.mean(); v = np.dot(x, x) / len(x)
    return np.array([np.dot(x[:len(x) - k], x[k:]) / len(x) / v for k in range(maxlag + 1)])


def ess(x):
    r = acf(x, min(len(x) - 1, 3000))
    s = 0.0
    for k in range(1, len(r)):
        if r[k] <= 0:
            break
        s += r[k]
    return len(x) / (1 + 2 * s)


STEPS = [(0.1, lm.BLUE), (1.5, A), (15.0, lm.CORAL)]
N_IT = 5000


def chains():
    rng = np.random.default_rng(7)
    logp = lambda x: np.logaddexp(np.log(0.6) - (x + 1.2) ** 2 / (2 * 0.45 ** 2),
                                  -(x - 1.3) ** 2 / (2 * 0.7 ** 2))
    return [metropolis(logp, 4.0, s, N_IT, rng) for s, _ in STEPS]


def fig_stepsize(res):
    Z = quad(ptilde, -np.inf, np.inf)[0]
    fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.5),
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    xg = np.linspace(-3.5, 4.5, 400)
    for k, ((s, col), (x, ar)) in enumerate(zip(STEPS, res)):
        ax = axes[0, k]
        ax.plot(np.arange(N_IT), x, color=col, lw=0.45)
        ax.set_ylim(-3.2, 4.5); ax.set_xlim(0, N_IT)
        ax.set_xticks([0, 2500, 5000]); ax.set_xticklabels(["0", "2500", "5000"])
        ax.set_title(f"({'abc'[k]}) step size {s:g}", loc="left", fontsize=8.5)
        ax.text(0.97, 0.04, f"accepted {ar:.0%}", transform=ax.transAxes, ha="right",
                fontsize=7.4, color=lm.INK)
        if k == 0:
            ax.set_ylabel("$x_t$")
        ax.set_xlabel("iteration $t$", labelpad=1)
        ax2 = axes[1, k]
        ax2.hist(x[500:], bins=np.linspace(-3.5, 4.5, 50), density=True, color=col, alpha=0.4, lw=0)
        ax2.plot(xg, ptilde(xg) / Z, color=lm.INK, lw=1.0)
        ax2.set_yticks([]); ax2.set_xlim(-3.5, 4.5); ax2.set_ylim(0, 0.75)
        ax2.set_xlabel("$x$", labelpad=1)
        print("step", s, "acc", ar, "ESS", ess(x[500:]), "mean", x[500:].mean())
    axes[1, 0].text(-3.3, 0.62, "samples after 500\n(black: target)", fontsize=7.0)
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    lm.save(fig, __file__, "ch08_stepsize")


def fig_autocorr(res):
    fig, ax = lm.figure("text", aspect=0.42)
    L = 200
    for (s, col), (x, ar) in zip(STEPS, res):
        r = acf(x[500:], L)
        e = ess(x[500:])
        ax.plot(range(L + 1), r, color=col, lw=1.5)
        print("acf", s, r[[1, 10, 50, 100, 200]], "ESS", e)
    ax.axhline(0, color=lm.GRAY, lw=0.6)
    ax.set_xlim(0, L); ax.set_ylim(-0.1, 1.02)
    ax.set_xlabel("lag $k$"); ax.set_ylabel("autocorrelation $\\rho_k$")
    e = [ess(x[500:]) for x, _ in res]
    ax.text(100, 0.86, f"step 0.1 (ESS $\\approx$ {e[0]:.0f})", color=lm.BLUE, fontsize=7.8)
    lm.annotate(ax, f"step 15 (ESS $\\approx$ {e[2]:.0f})", xy=(9, 0.38), xytext=(30, 0.55), color=lm.CORAL)
    lm.annotate(ax, f"step 1.5 (ESS $\\approx$ {e[1]:.0f})", xy=(5, 0.25), xytext=(30, 0.25), color=A)
    fig.tight_layout()
    lm.save(fig, __file__, "ch08_autocorr")


def banana_logp(v):
    x, y = v
    return -x ** 2 / (2 * 1.3 ** 2) - (y - 0.6 * x ** 2 + 1.0) ** 2 / (2 * 0.45 ** 2)


def fig_metro2d():
    rng = np.random.default_rng(12)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75), sharey=True)
    gx, gy = np.meshgrid(np.linspace(-3.6, 3.6, 300), np.linspace(-2.4, 5.4, 300))
    Zg = np.exp(banana_logp((gx, gy)))
    for ax in (ax1, ax2):
        ax.contour(gx, gy, Zg, levels=np.array([0.02, 0.1, 0.3, 0.6, 0.9]) * Zg.max(),
                   colors=[A], linewidths=0.6, alpha=0.6)
        ax.set_xlim(-3.6, 3.6); ax.set_ylim(-2.4, 5.4); ax.set_xlabel("$x_1$")
    x = np.array([2.6, -1.8]); lp = banana_logp(x)
    step = 0.5
    samples = []; acc = 0; n = 60000
    for i in range(n):
        y = x + step * rng.standard_normal(2)
        ly = banana_logp(y)
        ok = np.log(rng.random()) < ly - lp
        if i < 80:
            if ok:
                ax1.plot([x[0], y[0]], [x[1], y[1]], color=lm.INK, lw=0.8)
                ax1.plot(*y, "o", color=lm.INK, ms=2.2)
            else:
                ax1.plot([x[0], y[0]], [x[1], y[1]], color=lm.CORAL, lw=0.5, ls=":")
                ax1.plot(*y, "x", color=lm.CORAL, ms=3, mew=0.8)
        if ok:
            x, lp = y, ly; acc += 1
        samples.append(x.copy())
    samples = np.array(samples)
    ax1.plot(2.6, -1.8, "s", color=lm.INK, ms=4)
    ax1.text(2.72, -1.6, "start", fontsize=7.6, va="center")
    ax1.set_ylabel("$x_2$")
    ax1.set_title("(a) first 80 proposals", loc="left", fontsize=8.5)
    ax1.plot([], [], "o-", color=lm.INK, ms=2.2, lw=0.8, label="accepted")
    ax1.plot([], [], "x:", color=lm.CORAL, ms=3, lw=0.5, label="rejected")
    ax1.legend(loc="upper center", fontsize=7.2, handlelength=1.6)
    keep = samples[2000::12]
    ax2.scatter(keep[:, 0], keep[:, 1], s=1.5, color=lm.INK, alpha=0.35, lw=0)
    ax2.set_title(f"(b) {len(keep)} samples (every 12th after 2000)", loc="left", fontsize=8.5)
    print("banana acc", acc / n, "mean", samples[1000:].mean(0))
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch08_metro2d")


X0 = (2.6, 2.6)


def fig_gibbs():
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35), sharey=True)
    for ax, rho, lab in zip(axes, [0.6, 0.97], "ab"):
        gx, gy = np.meshgrid(np.linspace(-3.2, 3.2, 300), np.linspace(-3.2, 3.2, 300))
        Q = (gx ** 2 - 2 * rho * gx * gy + gy ** 2) / (1 - rho ** 2)
        ax.contour(gx, gy, Q, levels=[1, 4, 9], colors=[A], linewidths=0.7, alpha=0.7)
        x1, x2 = X0
        sd = np.sqrt(1 - rho ** 2)
        pts = [(x1, x2)]
        for t in range(25):
            x1 = rho * x2 + sd * rng.standard_normal(); pts.append((x1, x2))
            x2 = rho * x1 + sd * rng.standard_normal(); pts.append((x1, x2))
        pts = np.array(pts)
        print("gibbs rho", rho, "after 1,2,5,25 sweeps", pts[[2, 4, 10, 50]].round(2).tolist())
        ax.plot(pts[:, 0], pts[:, 1], color=lm.CORAL, lw=0.8)
        ax.plot(pts[::2, 0], pts[::2, 1], "o", color=lm.CORAL, ms=2.2)
        ax.plot(*X0, "s", color=lm.INK, ms=3.5)
        ax.set_aspect("equal"); ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
        ax.set_xlabel("$x_1$")
        ax.set_title(f"({lab}) correlation $\\rho={rho}$", loc="left", fontsize=8.5)
    axes[0].set_ylabel("$x_2$")
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch08_gibbs")


if __name__ == "__main__":
    fig_chain()
    res = chains()
    fig_stepsize(res)
    fig_autocorr(res)
    fig_metro2d()
    fig_gibbs()
