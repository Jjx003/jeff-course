"""Ch02: Thompson sampling on the three-arm Bernoulli running example.

ch02_thompson_strips.pdf -- one simulated run: the Beta posterior of each arm
   after t = 0, 10, 100, 1000 pulls, the posterior sample drawn for each arm at
   the next step (triangles), and which arm wins (largest sample).
ch02_matching.pdf -- probability matching: for the posterior at t = 30 of the same run,
   P(arm a is best | data) computed by numerical integration vs the fraction of
   20,000 Thompson draws that pick arm a.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy import stats
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT
MU = np.array([0.30, 0.50, 0.60])
COLS = [lm.BLUE, lm.GOLD, A]
K = 3

rng = np.random.default_rng(37)
snap_at = [0, 10, 100, 1000]               # numbers of pulls already made
S = np.zeros(K); F = np.zeros(K)
snaps = {}
for t in range(1, max(snap_at) + 2):          # t = step number
    theta = rng.beta(S + 1, F + 1)
    a = int(np.argmax(theta))
    if t - 1 in snap_at:
        snaps[t - 1] = (S.copy(), F.copy(), theta.copy(), a)
    r = rng.random() < MU[a]
    S[a] += r; F[a] += 1 - r
    if t == 30:
        S30, F30 = S.copy(), F.copy()
for t, (s, f, th, a) in snaps.items():
    print(t, "succ", s, "fail", f, "samples", th.round(3), "chosen", a + 1)

x = np.linspace(0, 1, 801)
fig, axs = lm.figure("wide", aspect=0.30, ncols=4, gridspec_kw=dict(wspace=0.18))
for ax, t in zip(axs, snap_at):
    s, f, th, a = snaps[t]
    top = 0
    for k in range(K):
        d = stats.beta.pdf(x, s[k] + 1, f[k] + 1)
        top = max(top, d.max())
        if t == 0:          # all three identical and flat: draw once, in grey
            if k == 0:
                ax.fill_between(x, d, color=lm.GRAY, alpha=0.12, lw=0)
                ax.plot(x, d, color=lm.GRAY, lw=1.3)
            continue
        ax.fill_between(x, d, color=COLS[k], alpha=0.16, lw=0)
        ax.plot(x, d, color=COLS[k], lw=1.3)
    ymax = top * 1.18
    for k in range(K):
        ax.plot([MU[k]] * 2, [0, ymax * 0.06], color=COLS[k], lw=1.0)
        ms = 7 if k == a else 5
        ax.plot(th[k], -ymax * 0.07, marker="^", ms=ms, color=COLS[k],
                mec=lm.INK if k == a else COLS[k], mew=0.9 if k == a else 0, clip_on=False, zorder=5)
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.tick_params(axis="x", pad=9)
    ax.set_title(f"after $t = {t:,}$ pulls".replace(",", "{,}"), fontsize=8.5)
    ax.text(0.02, 0.97, f"pull arm {a + 1}", transform=ax.transAxes, fontsize=7.5,
            color=COLS[a], va="top")
axs[0].text(0.5, 0.45, "all three posteriors\nare Beta(1, 1):\nflat", transform=axs[0].transAxes,
            ha="center", fontsize=7.5, color=lm.GRAY)
axs[3].text(0.04, 0.55, "arm 1: few\npulls, still\nwide", transform=axs[3].transAxes,
            fontsize=7.5, color=lm.BLUE)
for ax in axs:
    ax.set_xlabel(r"success probability $\theta$", fontsize=8)
lm.save(fig, __file__, "ch02_thompson_strips")

# ---------------------------------------------------------------- probability matching
a_, b_ = S30 + 1, F30 + 1
xs = np.linspace(0, 1, 20001)
pdfs = np.array([stats.beta.pdf(xs, a_[k], b_[k]) for k in range(K)])
cdfs = np.array([stats.beta.cdf(xs, a_[k], b_[k]) for k in range(K)])
p_best = []
for k in range(K):
    others = np.prod([cdfs[j] for j in range(K) if j != k], axis=0)
    p_best.append(np.trapezoid(pdfs[k] * others, xs))
p_best = np.array(p_best)
draws = rng.beta(a_[:, None], b_[:, None], size=(K, 20000)).argmax(0)
freq = np.bincount(draws, minlength=K) / 20000
print("t=30 counts S", S30, "F", F30, "P(best)", p_best.round(4), "TS freq", freq.round(4))

fig, (ax1, ax2) = lm.figure("wide", aspect=0.30, ncols=2,
                            gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.28))
for k in range(K):
    d = pdfs[k]
    ax1.fill_between(xs, d, color=COLS[k], alpha=0.18, lw=0)
    ax1.plot(xs, d, color=COLS[k], lw=1.4)
    pk = xs[np.argmax(d)]
    ax1.text(pk, d.max() + 0.12, f"arm {k+1}: {int(S30[k])} of {int(S30[k]+F30[k])}",
             ha="left" if pk < 0.05 else "center", fontsize=8, color=COLS[k])
ax1.set_xlim(0, 1)
ax1.set_ylim(0, pdfs.max() * 1.25)
ax1.set_yticks([])
ax1.spines["left"].set_visible(False)
ax1.set_xlabel(r"success probability $\theta$")
ax1.text(-0.04, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")
w = 0.36
xk = np.arange(1, K + 1)
ax2.bar(xk - w / 2, 100 * p_best, width=w, color=COLS, alpha=0.45)
ax2.bar(xk + w / 2, 100 * freq, width=w, color=COLS)
for k in range(K):
    ax2.text(xk[k] - w / 2, 100 * p_best[k] + 2, f"{100*p_best[k]:.0f}", ha="center", fontsize=7.5)
    ax2.text(xk[k] + w / 2, 100 * freq[k] + 2, f"{100*freq[k]:.0f}", ha="center", fontsize=7.5)
ax2.set_xticks(xk)
ax2.set_xticklabels(["arm 1", "arm 2", "arm 3"])
ax2.set_ylabel("percent")
ax2.set_ylim(0, 100)
ax2.text(0.98, 0.97, "pale: $P$(arm is best $|$ data)\nsolid: share of Thompson picks",
         transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, color=lm.GRAY)
ax2.text(-0.2, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_matching")
