"""Chapter 6, figure ch06_brownian: why noise must scale like sqrt(dt).

Random walks on [0, 1] built from n = 1/dt Gaussian steps.
(a) step standard deviation sqrt(dt): the walk keeps the same overall size
    however finely we chop time (the shaded band is +-2 sqrt(t)).
(b) step standard deviation dt: the walk shrinks to nothing as dt -> 0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.75), sharey=True,
                        gridspec_kw=dict(wspace=0.12))
ns = [10, 100, 10000]
cols = [lm.GOLD, lm.BLUE, lm.ACCENT]
tt = np.linspace(0, 1, 200)
for ax, mode, title in [(axs[0], "sqrt", r"(a) steps of size $\sqrt{dt}$"),
                        (axs[1], "lin", r"(b) steps of size $dt$")]:
    ax.fill_between(tt, -2 * np.sqrt(tt), 2 * np.sqrt(tt), color="#000000", alpha=0.05, lw=0)
    for n, c, seed in zip(ns, cols, [3, 1, 2]):
        rng = np.random.default_rng(seed)
        dt = 1.0 / n
        sd = np.sqrt(dt) if mode == "sqrt" else dt
        w = np.concatenate([[0], np.cumsum(sd * rng.standard_normal(n))])
        ax.plot(np.linspace(0, 1, n + 1), w, color=c, lw=0.9 if n < 10000 else 0.6,
                marker="o" if n == 10 else None, ms=2.2)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.set_xlabel("$t$", labelpad=1)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=0)
axs[0].set_ylim(-2.3, 2.3)
axs[0].set_ylabel("$w_t$", labelpad=1)
axs[0].text(0.55, -2.15, r"band: $\pm 2\sqrt{t}$", fontsize=7.5, color="#888888")
for n, c, y in zip(ns, cols, [1.95, 1.6, 1.25]):
    axs[1].text(0.03, y, f"$dt = 1/{n:,}$".replace(",", "{,}"), color=c, fontsize=7.5)
lm.save(fig, __file__, "ch06_brownian")
