"""Chapter 8: fidelity, coverage and copying on 2D toy "feature spaces".

All point clouds are synthetic 2D stand-ins for the features of a
pretrained network; FD is the Frechet distance between Gaussian fits,
precision/recall are the k-nearest-neighbour versions with k = 3.

ch08_blind : eight-bump ring (1,000 real points) against four generators
             with 1,000 samples each: a moment-matched Gaussian blur, every
             other bump, four adjacent bumps, and the truth.
ch08_knn   : 25 real and 25 generated points; k = 3 balls around the real
             points (precision) and around the generated points (recall).
ch08_trade : ring with unequal bump weights; a "temperature" knob tau
             multiplies every bump's width by tau and raises the bump
             weights to the power 1/tau^2 (renormalised), which is what
             raising the density to the power 1/tau^2 does when the bumps
             are well separated.  Precision/recall and FD against tau.
ch08_memo  : a ring-shaped distribution, 500 training points; generators
             that copy a random training point and add Gaussian jitter of
             size h.  Nearest-training-point distances, FD against the
             training set's statistics (common practice), and a novelty ratio (median nearest-training
             distance of the samples / that of 500 held-out real points).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch08_common import fid, prec_rec, knn_radii, _pdist, ring_sample, RING_MU, RING_S

lm.setup(accent="C2185B")


def clean(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)


def dots(ax, P, col, s=1.6, alpha=0.6):
    ax.scatter(P[:, 0], P[:, 1], s=s, color=col, alpha=alpha, lw=0, rasterized=True)


# ================================================================ ch08_blind
rng = np.random.default_rng(1)
n = 1000
R = ring_sample(n, rng)
C = np.cov(ring_sample(200000, rng).T)
models = [("(a) matched blur", rng.multivariate_normal(np.zeros(2), C, size=n)),
          ("(b) every other bump", ring_sample(n, rng, which=[0, 2, 4, 6])),
          ("(c) adjacent bumps", ring_sample(n, rng, which=[0, 1, 2, 3])),
          ("(d) the truth", ring_sample(n, rng))]
fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.15), gridspec_kw=dict(wspace=0.07))
for ax, (title, F) in zip(axs, models):
    clean(ax, 3.3)
    dots(ax, R, "#b5b8bd", s=1.4, alpha=0.5)
    dots(ax, F, lm.ACCENT, s=1.6, alpha=0.6)
    fd = fid(R, F); p, r = prec_rec(R, F)
    print(f"{title:26s} FD {fd:.3f}  precision {p:.3f}  recall {r:.3f}")
    ax.set_title(title, fontsize=8, loc="left", pad=3)
    ax.set_xlabel(f"FD ${fd:.3f}$\nprecision ${p:.2f}$\nrecall ${r:.2f}$", fontsize=7.5, linespacing=1.3, labelpad=3)
lm.save(fig, __file__, "ch08_blind")


# ================================================================ ch08_knn
rng = np.random.default_rng(11)
def crescent(m, rng, a0, a1, r0=1.0, sd=0.09, dx=0.0, dy=0.0):
    th = rng.uniform(a0, a1, m); r = r0 + sd * rng.standard_normal(m)
    return np.c_[r * np.cos(th) + dx, r * np.sin(th) + dy]
Rk = crescent(25, rng, 0.0, np.pi)
Fk = np.vstack([crescent(19, rng, 0.0, 0.55 * np.pi, sd=0.07),     # covers only the right part
                crescent(6, rng, 0.0, 2 * np.pi, r0=0.25, sd=0.25, dy=0.35)])  # plus some junk
k = 3
rR, rF = knn_radii(Rk, k), knn_radii(Fk, k)
inR = (_pdist(Fk, Rk) <= rR[None]).any(1)
inF = (_pdist(Rk, Fk) <= rF[None]).any(1)
print(f"knn toy: precision {inR.mean():.2f} ({inR.sum()}/25)  recall {inF.mean():.2f} ({inF.sum()}/25)")
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.85), gridspec_kw=dict(wspace=0.08))
for ax, (balls, rad, bcol, pts, inside, pcol, title, lab) in zip(axs, [
        (Rk, rR, lm.GRAY, Fk, inR, lm.ACCENT, "(a) precision: generated points\n     inside the real balls", "precision"),
        (Fk, rF, lm.ACCENT, Rk, inF, "#55595f", "(b) recall: real points\n     inside the generated balls", "recall")]):
    for c, rr in zip(balls, rad):
        ax.add_patch(plt.Circle(c, rr, color=bcol, alpha=0.10, lw=0))
        ax.add_patch(plt.Circle(c, rr, fill=False, ec=bcol, alpha=0.35, lw=0.4))
    ax.scatter(balls[:, 0], balls[:, 1], s=3, color=bcol, lw=0, alpha=0.8)
    ax.scatter(pts[inside, 0], pts[inside, 1], s=13, color=pcol, lw=0, zorder=3)
    ax.scatter(pts[~inside, 0], pts[~inside, 1], s=13, facecolor="white", edgecolor=pcol, lw=0.9, zorder=3)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-0.35, 1.45); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=7.5, loc="left", pad=3, linespacing=1.15)
    ax.set_xlabel(f"{lab} $= {inside.sum()}/25 = {inside.mean():.2f}$", fontsize=8, labelpad=3)
lm.save(fig, __file__, "ch08_knn")


# ================================================================ ch08_trade
w = np.array([6, 5, 4, 3, 2.5, 2, 1.5, 1.0]); w /= w.sum()
rng = np.random.default_rng(2)
n = 1500
Rt = ring_sample(n, rng, w=w)
taus = np.array([0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0])


def tempered(tau, m, rng):
    wt = w ** (1 / tau ** 2); wt /= wt.sum()
    return ring_sample(m, rng, s=RING_S * tau, w=wt)


res = []
for tau in taus:
    F = tempered(tau, n, np.random.default_rng(10))
    p, r = prec_rec(Rt, F); res.append((fid(Rt, F), p, r))
res = np.array(res)
for tau, (fd, p, r) in zip(taus, res):
    print(f"tau {tau:4.2f}  FD {fd:.3f}  precision {p:.3f}  recall {r:.3f}")
fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.55))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.42)
top = gs[0].subgridspec(1, 3, wspace=0.15)
bot = gs[1].subgridspec(1, 2, wspace=0.42)
for j, tau in enumerate([0.4, 1.0, 2.0]):
    ax = fig.add_subplot(top[j])
    clean(ax, 3.0)
    dots(ax, Rt[:600], "#c3c6ca", s=1.2, alpha=0.5)
    dots(ax, tempered(tau, 600, np.random.default_rng(20)), lm.ACCENT, s=1.4, alpha=0.6)
    ax.set_title(fr"$\tau = {tau:g}$", fontsize=8.5, pad=2)
ax = fig.add_subplot(bot[0])
ax.plot(res[:, 2], res[:, 1], color=lm.ACCENT, lw=1.4, marker="o", ms=2.6)
spots = {0.3: (0.47, 0.86), 0.5: (0.62, 0.80), 1.0: (0.74, 0.72), 2.0: (0.78, 0.60), 3.0: (0.80, 0.48)}
for tau, (fd, p, r) in zip(taus, res):
    if tau in spots:
        lm.annotate(ax, fr"$\tau={tau:g}$", (r, p), spots[tau])
ax.set_xlim(0.35, 1.03); ax.set_ylim(0.4, 1.03)
ax.set_xlabel("recall (coverage)", fontsize=8); ax.set_ylabel("precision (fidelity)", fontsize=8)
ax.set_title("(a) the trade-off curve", fontsize=8, loc="left", pad=3)
ax = fig.add_subplot(bot[1])
ax.semilogy(taus, res[:, 0], color=lm.INK, lw=1.4, marker="o", ms=2.6)
ax.axvline(1.0, color="#cccccc", lw=0.7, ls="--", zorder=0)
ax.set_xlabel(r"temperature $\tau$", fontsize=8); ax.set_ylabel("FD (log scale)", fontsize=8)
ax.set_title("(b) one number", fontsize=8, loc="left", pad=3)
lm.annotate(ax, "too few bumps", (0.45, res[taus == 0.45, 0][0]), (1.3, 1.2))
lm.annotate(ax, "too blurry", (2.5, res[taus == 2.5, 0][0]), (1.85, 0.03))
lm.save(fig, __file__, "ch08_trade")


# ================================================================ ch08_memo
def annulus(m, rng):
    th = rng.uniform(0, 2 * np.pi, m); r = 2 + 0.15 * rng.standard_normal(m)
    return np.c_[r * np.cos(th), r * np.sin(th)]


rng = np.random.default_rng(3)
Ntr = 500
train, hold = annulus(Ntr, rng), annulus(500, rng)
d_hold = _pdist(hold, train).min(1)
REPS = 40   # average FD over repeated draws of 500 samples
fd_fresh = np.mean([fid(train, annulus(500, np.random.default_rng(1000 + i))) for i in range(REPS)])


def copier(h, m, seed):
    g = np.random.default_rng(seed)
    return train[g.integers(Ntr, size=m)] + h * g.standard_normal((m, 2))


hs = np.array([0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4])
fds, nov = [], []
for h in hs:
    fds.append(np.mean([fid(train, copier(h, 500, 7 + i)) for i in range(REPS)]))
    S = copier(h, 500, 7)
    nov.append(np.median(_pdist(S, train).min(1)) / np.median(d_hold))
fds, nov = np.array(fds), np.array(nov)
for h, f_, v in zip(hs, fds, nov):
    print(f"h {h:5.3f}  FD {f_:.4f}  novelty ratio {v:.2f}")
print(f"FD of 500 fresh real points: {fd_fresh:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), gridspec_kw=dict(wspace=0.45))
ax = axs[0]
bins = np.linspace(0, 0.25, 41)
d_copy = _pdist(copier(0.005, 500, 7), train).min(1)
d_gen = _pdist(copier(0.1, 500, 7), train).min(1)
ax.hist(d_hold, bins=bins, color=lm.GRAY, alpha=0.45, lw=0)
ax.hist(d_gen, bins=bins, histtype="step", color=lm.BLUE, lw=1.2)
ax.hist(d_copy, bins=bins, histtype="step", color=lm.ACCENT, lw=1.2)
ax.set_xlim(0, 0.25); ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("distance to nearest training point", fontsize=8)
ax.text(0.024, ax.get_ylim()[1] * 0.92, "copier\n$h = 0.005$", color=lm.ACCENT, fontsize=7, va="top")
ax.text(0.13, ax.get_ylim()[1] * 0.42, "fresh real\npoints", color="#6a6e74", fontsize=7)
ax.text(0.16, ax.get_ylim()[1] * 0.2, r"jitter $h = 0.1$", color=lm.BLUE, fontsize=7)
ax.set_title("(a) how close to the training set?", fontsize=8, loc="left", pad=3)
ax = axs[1]
ax.plot(hs, fds, color=lm.INK, lw=1.4, marker="o", ms=2.4)
ax.axhline(fd_fresh, color=lm.GRAY, lw=0.8, ls="--")
ax.text(0.0, fd_fresh - 0.0006, "FD of fresh real points", color="#6a6e74", fontsize=7, ha="left", va="top")
ax.text(0.30, fds[hs == 0.3][0] - 0.0012, "FD", color=lm.INK, fontsize=7.5, ha="left", va="top")
ax.text(0.06, 0.0045, "novelty", color=lm.ACCENT, fontsize=7.5, ha="left")
ax.set_xlabel("jitter $h$", fontsize=8); ax.set_ylabel("FD", fontsize=8)
ax.set_ylim(0, 0.026)
ax2 = ax.twinx()
ax2.plot(hs, nov, color=lm.ACCENT, lw=1.4, marker="o", ms=2.4)
ax2.set_ylabel("novelty ratio", fontsize=8, color=lm.ACCENT)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(lm.ACCENT)
ax2.tick_params(axis="y", colors=lm.ACCENT)
ax2.set_ylim(0, None)
ax.set_title("(b) FD prefers the copier", fontsize=8, loc="left", pad=3)
lm.save(fig, __file__, "ch08_memo")
