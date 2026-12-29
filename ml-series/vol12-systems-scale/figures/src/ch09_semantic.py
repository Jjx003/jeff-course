"""Chapter 9: the threshold of a semantic cache (synthetic similarities).

For each incoming query we look up its nearest cached query by cosine
similarity of embeddings. Synthetic stand-in: 40% of queries have a cached
neighbour with the same intent, similarity ~ 0.70 + 0.30 * Beta(6, 1.6);
4% have a near-duplicate with a different meaning ("cancel my order" /
"don't cancel my order"), similarity ~ 0.90 + 0.095 * Beta(3, 2); the
other 56% have only a different-intent neighbour, similarity
~ 0.50 + 0.45 * Beta(4, 3). A query is served from cache when similarity
>= tau. (a) The two histograms. (b) Fraction of all requests served from
cache, and fraction served a wrong (different-intent) answer, against tau.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(11)
n = 200_000
u = rng.random(n)
same = u < 0.40
trap = (u >= 0.40) & (u < 0.44)      # near-duplicate wording, different meaning
sim = np.where(same, 0.70 + 0.30 * rng.beta(6, 1.6, n), 0.50 + 0.45 * rng.beta(4, 3, n))
sim = np.where(trap, 0.90 + 0.095 * rng.beta(3, 2, n), sim)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7), gridspec_kw=dict(wspace=0.3))
bins = np.linspace(0.50, 1.0, 51)
ax1.hist(sim[same], bins=bins, color=lm.GREEN, alpha=0.6, weights=np.full(same.sum(), 1 / n))
other = ~same & ~trap
ax1.hist(sim[other], bins=bins, color=lm.CORAL, alpha=0.5, weights=np.full(other.sum(), 1 / n))
ax1.hist(sim[trap], bins=bins, color=lm.PURPLE, alpha=0.8, weights=np.full(trap.sum(), 1 / n))
tau = 0.92
ym = ax1.get_ylim()[1]
ax1.set_ylim(0, 1.8 * ym)
ax1.axvline(tau, color=lm.INK, lw=0.9, ls="--")
ax1.text(tau + 0.006, 1.68 * ym, f"$\\tau={tau}$", fontsize=8, ha="left")
ax1.text(0.505, 1.27 * ym, "neighbour has\na different\nintent (cached\nanswer wrong)", color=lm.CORAL,
         fontsize=7.5)
lm.annotate(ax1, "same intent\n(right answer)", xy=(0.96, 0.95 * ym), xytext=(0.72, 1.4 * ym),
            color="#2C7A45")
lm.annotate(ax1, "near-duplicate,\nopposite meaning", xy=(0.95, 0.1 * ym), xytext=(0.645, 0.88 * ym),
            color=lm.PURPLE)
ax1.set_xlabel("cosine similarity to nearest cached query")
ax1.set_yticks([])
ax1.spines["left"].set_visible(False)
ax1.set_title("(a) two overlapping populations", loc="left", fontsize=8.5)

taus = np.linspace(0.75, 0.995, 120)
served = np.array([(sim >= t).mean() for t in taus])
wrong = np.array([((sim >= t) & ~same).mean() for t in taus])
ax2.plot(taus, served * 100, color=lm.ACCENT)
ax2.plot(taus, wrong * 100, color=lm.CORAL)
ax2.text(0.86, 58, "served from cache", color=lm.ACCENT, fontsize=8)
ax2.text(0.758, 8, "served a\nwrong answer", color=lm.CORAL, fontsize=8)
for t in [0.85, 0.92, 0.97]:
    s, w = (sim >= t).mean() * 100, ((sim >= t) & ~same).mean() * 100
    ax2.plot([t, t], [w, s], color=lm.GRAY, lw=0.6, ls=":")
    ax2.text(t + 0.004, s + 1.5, f"{s:.0f}%", fontsize=7.2, color=lm.ACCENT, ha="left")
    lx, ly = {0.85: (0.822, 24), 0.92: (0.893, 14), 0.97: (0.942, 10)}[t]
    ax2.annotate(f"{w:.1f}%", xy=(t, w), xytext=(lx, ly), fontsize=7.2, color=lm.CORAL, ha="center",
                 arrowprops=dict(arrowstyle="-", color=lm.CORAL, lw=0.6))
    print(t, round(s, 2), round(w, 2), "precision", round(1 - w / s, 4))
ax2.set_xlabel("threshold $\\tau$")
ax2.set_ylabel("% of all requests")
ax2.set_ylim(0, 75)
ax2.set_title("(b) what the threshold buys and costs", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_semantic")
