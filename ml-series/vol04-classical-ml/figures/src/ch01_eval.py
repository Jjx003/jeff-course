"""Chapter 1: honest evaluation.
ch01_peeking: 'models' that guess at random, scored on a 100-example test set
with random labels; choosing the best by test score inflates it.
ch01_shift: k-NN regression (k = 5) trained on x in [0, 4], deployed on
x in [5, 8]: the i.i.d. assumption fails. All data synthetic, seeded."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def fig_peeking():
    rng = np.random.default_rng(11)
    n_test, M = 100, 1000
    y = rng.integers(0, 2, n_test)
    guesses = rng.integers(0, 2, (M, n_test))
    acc = (guesses == y).mean(1)
    best = acc.argmax()
    # the 'best' model on fresh data: it is still a coin flip
    # (a guesser ignores its input, so on fresh data its answers are fresh coin flips)
    y_fresh = rng.integers(0, 2, 10000); g_fresh = rng.integers(0, 2, 10000)
    fresh = (g_fresh == y_fresh).mean()
    print("best test acc", acc[best], "fresh acc", fresh)
    # expected max over M models (Monte Carlo, 300 repeats)
    Ms = np.unique(np.round(np.geomspace(1, 10000, 25)).astype(int))
    reps = 300
    maxacc = np.empty((reps, len(Ms)))
    for r in range(reps):
        a = rng.binomial(n_test, 0.5, Ms.max()) / n_test
        maxacc[r] = [a[:m].max() for m in Ms]
    mean = maxacc.mean(0); lo, hi = np.percentile(maxacc, [10, 90], axis=0)
    print("E[max] at M=1,10,100,1000,10000:", [round(mean[Ms == m][0], 3) for m in (1, 10, 100, 1000, 10000)])

    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.1]))
    ax = axs[0]
    bins = np.arange(0.295, 0.715, 0.01)
    ax.hist(acc, bins=bins, color=lm.GRAY, alpha=0.7, lw=0)
    ax.hist([acc[best]], bins=bins, color=lm.ACCENT, lw=0)
    ax.axvline(0.5, color=lm.INK, lw=0.8, ls=":")
    lm.annotate(ax, f"the winner:\n{100*acc[best]:.0f}% on the test set,\n{100*fresh:.0f}% on fresh data",
                (acc[best], 2), (0.565, 44), color=lm.ACCENT)
    ax.set_xlabel("test-set accuracy"); ax.set_ylabel("number of models")
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7]); ax.set_xticklabels(["30%", "40%", "50%", "60%", "70%"])
    ax.set_title("(a) 1000 random guessers, one test set", fontsize=8.5, loc="left")
    ax = axs[1]
    ax.fill_between(Ms, lo, hi, color=lm.ACCENT, alpha=0.15, lw=0)
    ax.plot(Ms, mean, color=lm.ACCENT)
    ax.axhline(0.5, color=lm.INK, lw=0.8, ls=":")
    ax.text(10000, 0.492, "true accuracy of every model", fontsize=7.5, va="top", ha="right", color="#555555")
    ax.text(20, 0.652, "best test score", color=lm.ACCENT, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1000", "10000"])
    ax.set_yticks([0.5, 0.55, 0.6, 0.65, 0.7]); ax.set_yticklabels(["50%", "55%", "60%", "65%", "70%"])
    ax.set_ylim(0.47, 0.72)
    ax.set_xlabel("number of models compared on the test set")
    ax.set_title("(b) the more you compare, the more you fool yourself", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch01_peeking")


def f(x):
    return np.sin(x) + 0.3 * x


def knn_reg(xtr, ytr, xq, k=5):
    d = np.abs(xq[:, None] - xtr[None])
    idx = np.argsort(d, axis=1)[:, :k]
    return ytr[idx].mean(1)


def fig_shift():
    rng = np.random.default_rng(2)
    xtr = rng.uniform(0, 4, 40); ytr = f(xtr) + rng.normal(0, 0.2, 40)
    xin = rng.uniform(0, 4, 2000); yin = f(xin) + rng.normal(0, 0.2, 2000)
    xout = rng.uniform(5, 8, 2000); yout = f(xout) + rng.normal(0, 0.2, 2000)
    mse_in = ((knn_reg(xtr, ytr, xin) - yin) ** 2).mean()
    mse_out = ((knn_reg(xtr, ytr, xout) - yout) ** 2).mean()
    print("MSE in range", mse_in, "MSE shifted", mse_out)
    xd = rng.uniform(5, 8, 25); yd = f(xd) + rng.normal(0, 0.2, 25)
    g = np.linspace(-0.2, 8.2, 900)
    fig, ax = lm.figure("text", aspect=0.48)
    ax.axvspan(0, 4, color=lm.BLUE, alpha=0.07, lw=0)
    ax.axvspan(5, 8, color=lm.CORAL, alpha=0.08, lw=0)
    ax.plot(g, f(g), color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
    ax.plot(g, knn_reg(xtr, ytr, g), color=lm.ACCENT, lw=1.6, drawstyle="steps-mid")
    ax.scatter(xtr, ytr, s=12, color=lm.BLUE, zorder=4, edgecolor="white", lw=0.3)
    ax.scatter(xd, yd, s=14, facecolor="white", edgecolor=lm.CORAL, lw=0.9, zorder=4)
    ax.text(2.0, 4.25, "training data\n(where we looked)", ha="center", fontsize=7.5, color=lm.BLUE, va="top")
    ax.text(6.5, 4.25, "deployment\n(where we're used)", ha="center", fontsize=7.5, color=lm.CORAL, va="top")
    ax.text(2.0, -0.85, f"test error {mse_in:.2f}", ha="center", fontsize=7.5, color="#444444")
    ax.text(6.5, -0.85, f"test error {mse_out:.2f}", ha="center", fontsize=7.5, color="#444444")
    lm.annotate(ax, "5-NN prediction:\nflat beyond the data", (5.7, 0.75), (4.05, 2.75), color=lm.ACCENT)
    ax.text(0.12, -0.12, "truth", fontsize=7.5, color="#666666", ha="left", va="top")
    ax.set_xlim(-0.2, 8.2); ax.set_ylim(-1.05, 4.3)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    lm.save(fig, __file__, "ch01_shift")


if __name__ == "__main__":
    fig_peeking()
    fig_shift()
