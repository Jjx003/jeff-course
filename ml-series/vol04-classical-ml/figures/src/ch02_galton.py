"""Chapter 2: regression to the mean.
ch02_galton: synthetic father/son heights (bivariate Gaussian, both means 175 cm,
both sds 7 cm, correlation 0.5, 2000 pairs; NOT Galton's real data). Shows the line y = x,
the regression of son on father, the regression of father on son, and the
average son height within 2-cm bins of father height."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

lm.setup(accent="A93226")
rng = np.random.default_rng(1886)
mu, sd, rho, N = 175.0, 7.0, 0.5, 2000
C = sd ** 2 * np.array([[1, rho], [rho, 1]])
F, S = rng.multivariate_normal([mu, mu], C, N).T
print("sample corr", np.corrcoef(F, S)[0, 1].round(3))
b_sf = np.cov(F, S)[0, 1] / F.var(ddof=1)   # slope of son on father
b_fs = np.cov(F, S)[0, 1] / S.var(ddof=1)   # slope of father on son
print("slopes", b_sf.round(3), b_fs.round(3))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.05),
                             gridspec_kw=dict(width_ratios=[1.0, 1.0]))
lo, hi = 152, 198
ax.scatter(F, S, s=2.5, color=lm.GRAY, alpha=0.35, lw=0, zorder=1)
vals, vecs = np.linalg.eigh(C)
ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
ax.add_patch(Ellipse((mu, mu), 2 * 2 * np.sqrt(vals[1]), 2 * 2 * np.sqrt(vals[0]), angle=ang,
                     fill=False, ec="#bbbbbb", lw=0.8, ls=(0, (3, 2)), zorder=0))
xx = np.array([lo, hi])
ax.plot(xx, xx, color=lm.INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
ax.plot(xx, S.mean() + b_sf * (xx - F.mean()), color=lm.ACCENT, lw=2.0, zorder=3)
ax.plot(F.mean() + b_fs * (xx - S.mean()), xx, color=lm.BLUE, lw=1.4, zorder=3)
edges = np.arange(160, 192, 2.0)
cx, cy = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (F >= a) & (F < b)
    if m.sum() >= 12:
        cx.append(F[m].mean()); cy.append(S[m].mean())
ax.scatter(cx, cy, s=20, color=lm.ACCENT, edgecolor="white", lw=0.7, zorder=4)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xticks([160, 170, 180, 190]); ax.set_yticks([160, 170, 180, 190])
ax.set_xlabel("father's height (cm)"); ax.set_ylabel("son's height (cm)")
ax.set_title("(a) 2000 father–son pairs", loc="left", fontsize=9)
ax.text(197.5, 189.5, "$y=x$", fontsize=8.5, ha="right")
lm.annotate(ax, "son on father\n(slope $\\approx 0.5$)", xy=(157, S.mean() + b_sf * (157 - F.mean())),
            xytext=(153.5, 184), color=lm.ACCENT)
ax.text(166.5, 153.5, "father on son", color=lm.BLUE, fontsize=8, ha="left", va="bottom")
lm.annotate(ax, "average son, per\n2-cm band of fathers", xy=(cx[-2] + 0.3, cy[-2] - 0.4), xytext=(178, 158),
            color=lm.ACCENT)
# (b) histograms
bins = np.arange(150, 201, 2.0)
tall = F >= 185
bx.hist(F, bins=bins, histtype="step", color=lm.GRAY, lw=1.0, density=True)
bx.hist(F[tall], bins=bins, color=lm.BLUE, alpha=0.55, density=True)
bx.hist(S[tall], bins=bins, color=lm.ACCENT, alpha=0.45, density=True)
print("tall fathers", tall.sum(), "mean", F[tall].mean().round(1), "their sons", S[tall].mean().round(1),
      "sd sons", S[tall].std().round(1), "all sons sd", S.std().round(2), "all fathers sd", F.std().round(2))
bx.axvline(F[tall].mean(), color=lm.BLUE, lw=1.0, ls=(0, (3, 2)))
bx.axvline(S[tall].mean(), color=lm.ACCENT, lw=1.0, ls=(0, (3, 2)))
bx.axvline(mu, color=lm.GRAY, lw=0.8, ls=(0, (1, 2)))
bx.set_xlim(150, 200); bx.set_yticks([])
bx.spines["left"].set_visible(False)
bx.set_xlabel("height (cm)")
bx.set_title("(b) tallest fathers and their sons (areas scaled to 1)", loc="left", fontsize=9)
ymax = bx.get_ylim()[1]
bx.set_ylim(0, ymax * 1.12); ymax = ymax * 1.12
bx.text(151, ymax * 0.93, "all fathers (outline)", color="#555", fontsize=7.5, va="top")
bx.text(151, ymax * 0.80, "fathers $\\geq$185 cm", color=lm.BLUE, fontsize=7.5, va="top")
bx.text(151, ymax * 0.67, "their sons", color=lm.ACCENT, fontsize=7.5, va="top")
bx.text(F[tall].mean() + 0.6, ymax * 0.985, f"{F[tall].mean():.0f}", color=lm.BLUE, fontsize=7.5,
        va="top", ha="left")
bx.text(S[tall].mean() - 0.6, ymax * 0.985, f"{S[tall].mean():.0f}", color=lm.ACCENT, fontsize=7.5,
        va="top", ha="right")
bx.text(mu - 0.6, ymax * 0.985, "175", color="#777", fontsize=7.5, va="top", ha="right")
fig.tight_layout(w_pad=1.0)
lm.save(fig, __file__, "ch02_galton")
