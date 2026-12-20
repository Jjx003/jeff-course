"""Chapter 8: the Inception Score and the Frechet distance, computed exactly.

ch08_is       : four hypothetical generators over K = 10 classes, each
                described by the classifier outputs p(y|x) of its sample
                types; three example conditionals, the marginal p(y), and the
                exact Inception Score exp(E_x KL(p(y|x) || p(y))).
ch08_w2       : 1D 2-Wasserstein distance between N(0,1) and N(2,0.5^2):
                (a) the monotone (quantile) coupling as transport arrows;
                (b) 2,000 pairs from the optimal coupling versus the
                independent coupling, with exact E(X-Y)^2 for each.
ch08_fidparts : 2D Gaussian "features": real N(0, diag(4,1)) against four
                generated Gaussians; 2-sd ellipses and the exact split of the
                Frechet distance into mean term and covariance term.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm
from ch08_common import fid_stats

lm.setup(accent="C2185B")
K = 10


# ================================================================ ch08_is
def peaked(c, top):
    p = np.full(K, (1 - top) / (K - 1)); p[c] = top
    return p


def onehot(c):
    p = np.zeros(K); p[c] = 1.0
    return p


gens = [  # (title, list of p(y|x) for each sample type, equally likely)
    ("(a) sharp and varied", [peaked(c, 0.9) for c in range(K)]),
    ("(b) blurry", [peaked(c, 0.3) for c in range(K)]),
    ("(c) half the classes", [peaked(c, 0.9) for c in range(5)]),
    ("(d) one image per class", [onehot(c) for c in range(K)]),
]


def inception_score(types):
    P = np.array(types); marg = P.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(P > 0, P * np.log(P / marg), 0).sum(1)
    return np.exp(kl.mean()), marg


fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
outer = fig.add_gridspec(1, 4, wspace=0.18)
x = np.arange(K)
for g, (title, types) in enumerate(gens):
    IS, marg = inception_score(types)
    print(f"{title:28s} IS = {IS:.3f}")
    inner = outer[g].subgridspec(4, 1, hspace=0.25, height_ratios=[1, 1, 1, 1.25])
    show = [types[0], types[1 % len(types)], types[3 % len(types)]]
    for r in range(4):
        ax = fig.add_subplot(inner[r])
        vals = show[r] if r < 3 else marg
        col = lm.GRAY if r < 3 else lm.ACCENT
        ax.bar(x, vals, width=0.78, color=col, lw=0)
        ax.set_ylim(0, 1.0 if r < 3 else 0.3)
        ax.set_xlim(-0.6, K - 0.4)
        ax.set_yticks([]); ax.set_xticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        lab = [r"$p(y\,|\,\mathbf{x}_1)$", r"$p(y\,|\,\mathbf{x}_2)$", r"$p(y\,|\,\mathbf{x}_3)$", r"$p(y)$"][r]
        ax.text(K - 0.4, (1.0 if r < 3 else 0.3) * 0.97, lab, ha="right", va="top", fontsize=7,
                color=lm.INK if r < 3 else lm.ACCENT)
        if r == 0:
            ax.set_title(title, fontsize=8, loc="left", pad=3)
        if r == 3:
            ax.set_xlabel(f"IS $= {IS:.2f}$", fontsize=8.5, labelpad=3)
lm.save(fig, __file__, "ch08_is")


# ================================================================ ch08_w2
m1, s1, m2, s2 = 0.0, 1.0, 2.0, 0.5
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95), gridspec_kw=dict(wspace=0.32, width_ratios=[1.35, 1]))
ax = axs[0]
xs = np.linspace(-3.2, 4.0, 400)
ax.fill_between(xs, norm.pdf(xs, m1, s1), color=lm.BLUE, alpha=0.18, lw=0)
ax.plot(xs, norm.pdf(xs, m1, s1), color=lm.BLUE, lw=1.4)
ax.fill_between(xs, norm.pdf(xs, m2, s2), color=lm.ACCENT, alpha=0.15, lw=0)
ax.plot(xs, norm.pdf(xs, m2, s2), color=lm.ACCENT, lw=1.4)
qs = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
for q in qs:
    a, b = norm.ppf(q, m1, s1), norm.ppf(q, m2, s2)
    ax.annotate("", xy=(b, -0.33), xytext=(a, -0.07),
                arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=0.7, shrinkA=2, shrinkB=2,
                                mutation_scale=6))
    ax.plot([a], [-0.07], "o", ms=2.6, color=lm.BLUE, zorder=3)
    ax.plot([b], [-0.33], "o", ms=2.6, color=lm.ACCENT, zorder=3)
ax.text(-1.55, 0.33, r"$\mathcal{N}(0,1)$", color=lm.BLUE, fontsize=8, ha="center")
ax.text(3.35, 0.55, r"$\mathcal{N}(2,0.5^2)$", color=lm.ACCENT, fontsize=8, ha="center")
ax.set_ylim(-0.40, 0.86); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_position(("data", -0.40))
ax.set_xticks([-2, 0, 2, 4])
ax.set_title("(a) move each quantile to its partner", fontsize=8, loc="left", pad=3)

ax = axs[1]
rng = np.random.default_rng(4)
X = rng.normal(m1, s1, 1500)
Y_ind = rng.normal(m2, s2, 1500)
Y_opt = m2 + (s2 / s1) * (X - m1)
ax.scatter(X, Y_ind, s=1.2, color=lm.GRAY, alpha=0.45, lw=0, rasterized=True)
ax.plot(X, Y_opt, color=lm.ACCENT, lw=1.6)
e_opt = (m1 - m2) ** 2 + (s1 - s2) ** 2
e_ind = (m1 - m2) ** 2 + s1 ** 2 + s2 ** 2
ax.text(-2.9, 3.55, f"independent pairs:\n$\\mathbb{{E}}(X-Y)^2 = {e_ind:.2f}$", fontsize=7, color="#555555", va="top")
ax.text(2.9, 0.55, f"best pairing:\n${e_opt:.2f}$", fontsize=7, color=lm.ACCENT, ha="right", va="bottom")
ax.set_xlim(-3, 3); ax.set_ylim(0.3, 3.6)
ax.set_xlabel("$X$", fontsize=8, labelpad=1); ax.set_ylabel("$Y$", fontsize=8, labelpad=1)
ax.set_title("(b) two ways to pair them", fontsize=8, loc="left", pad=3)
print("W2^2 optimal", e_opt, "independent", e_ind)
lm.save(fig, __file__, "ch08_w2")


# ================================================================ ch08_fidparts
mr, Sr = np.zeros(2), np.diag([4.0, 1.0])
cases = [("(a) shifted", np.array([1.0, 0.0]), Sr),
         ("(b) too narrow", np.zeros(2), Sr / 4),
         ("(c) too broad", np.zeros(2), Sr * 2.25),
         ("(d) wrong shape", np.zeros(2), np.diag([1.0, 4.0]))]
th = np.linspace(0, 2 * np.pi, 200)


def ellipse(ax, m, S, **kw):
    w, V = np.linalg.eigh(S)
    pts = (V * (2 * np.sqrt(w))) @ np.vstack([np.cos(th), np.sin(th)])
    ax.plot(m[0] + pts[0], m[1] + pts[1], **kw)


fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.95))
gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 0.75], hspace=0.05, wspace=0.12)
rng = np.random.default_rng(5)
for i, (title, mg, Sg) in enumerate(cases):
    ax = fig.add_subplot(gs[0, i])
    R = rng.multivariate_normal(mr, Sr, 300)
    G = rng.multivariate_normal(mg, Sg, 300)
    ax.scatter(R[:, 0], R[:, 1], s=1.3, color=lm.GRAY, alpha=0.5, lw=0, rasterized=True)
    ax.scatter(G[:, 0], G[:, 1], s=1.3, color=lm.ACCENT, alpha=0.55, lw=0, rasterized=True)
    ellipse(ax, mr, Sr, color="#777777", lw=0.9, ls="--")
    ellipse(ax, mg, Sg, color=lm.ACCENT, lw=1.2)
    ax.set_xlim(-6.5, 6.5); ax.set_ylim(-4.6, 4.6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=8, loc="left", pad=3)
    tot, mt, ct = fid_stats(mr, Sr, mg, Sg)
    print(f"{title:18s} FD = {tot:.3f} (mean {mt:.3f}, cov {ct:.3f})")
    bx = fig.add_subplot(gs[1, i])
    bx.barh([0], [mt], color=lm.BLUE, height=0.55, lw=0)
    bx.barh([0], [ct], left=[mt], color=lm.ACCENT, height=0.55, lw=0)
    bx.set_xlim(0, 2.3); bx.set_ylim(-0.6, 0.6)
    bx.set_yticks([]); bx.spines["left"].set_visible(False)
    bx.set_xticks([0, 1, 2]); bx.tick_params(labelsize=7, length=2, pad=1)
    bx.text(2.3, 0.5, f"FD $= {tot:.2f}$", ha="right", va="bottom", fontsize=7.5)
fig.text(0.40, -0.05, "mean term", color=lm.BLUE, fontsize=7.5)
fig.text(0.50, -0.05, "covariance term", color=lm.ACCENT, fontsize=7.5)
lm.save(fig, __file__, "ch08_fidparts")
