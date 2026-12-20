"""Chapter 7: one-dimensional mixtures.
ch07_hook: 1000 synthetic measurements drawn from a two-component mixture
    (0.6 N(10, 1) + 0.4 N(12, 0.9^2)). (a) the best single Gaussian (ML
    fit) misses the lopsided shape; (b) a two-component mixture fitted by EM
    (initialised from the quartiles) matches it, and reveals the two hidden
    groups.
ch07_resp: (a) a mixture density as a sum of weighted bumps; (b) the
    responsibilities r_k(x) = pi_k N_k(x) / p(x); (c) with equal weights and
    a shared variance that shrinks, the responsibility of component 1 hardens
    into a step at the midpoint between the means: the k-means limit.
All data synthetic (seeded)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def npdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def em1d(x, mu, sd, pi, iters=500):
    mu, sd, pi = map(lambda a: np.array(a, float), (mu, sd, pi))
    for _ in range(iters):
        d = pi * npdf(x[:, None], mu, sd)
        r = d / d.sum(1, keepdims=True)
        Nk = r.sum(0)
        mu = (r * x[:, None]).sum(0) / Nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / Nk)
        pi = Nk / len(x)
    ll = np.log((pi * npdf(x[:, None], mu, sd)).sum(1)).sum()
    return mu, sd, pi, ll


def fig_hook():
    rng = np.random.default_rng(1)
    n = 1000
    z = rng.random(n) < 0.4
    x = np.where(z, rng.normal(12.0, 0.9, n), rng.normal(10.0, 1.0, n))
    m1, s1 = x.mean(), x.std()
    ll1 = np.log(npdf(x, m1, s1)).sum()
    mu, sd, pi, ll2 = em1d(x, np.quantile(x, [0.25, 0.75]), [x.std()] * 2, [0.5, 0.5])
    print(f"single Gaussian: mean {m1:.2f} sd {s1:.2f} ll {ll1:.1f}")
    print(f"mixture: mu {mu.round(2)} sd {sd.round(2)} pi {pi.round(2)} ll {ll2:.1f}")
    g = np.linspace(6.5, 15.5, 600)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.2), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    bins = np.linspace(6.5, 15.5, 46)
    for ax in axs:
        ax.hist(x, bins=bins, density=True, color="#d9d9d9", edgecolor="white", lw=0.4)
        ax.set_xlim(6.5, 15.5); ax.set_xlabel("measurement (arbitrary units)", labelpad=1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax = axs[0]
    ax.plot(g, npdf(g, m1, s1), color=lm.INK, lw=1.6)
    ax.set_title("(a) one Gaussian: wrong shape", fontsize=8.5, loc="left", pad=3)
    mix = (pi * npdf(g[:, None], mu, sd)).sum(1)
    diff = npdf(g, m1, s1) - mix
    xo = g[(g > 11) & (g < 14)][np.argmax(diff[(g > 11) & (g < 14)])]
    xu = g[(g > 11) & (g < 14)][np.argmin(diff[(g > 11) & (g < 14)])]
    xl = g[(g > 7) & (g < 11)][np.argmin(diff[(g > 7) & (g < 11)])]
    print("single-Gaussian misfit: under at", xl.round(2), xu.round(2), "over at", xo.round(2))
    lm.annotate(ax, "too little", (xl, npdf(xl, m1, s1)), (6.7, 0.33), color="#555555")
    lm.annotate(ax, "too much", (xo, npdf(xo, m1, s1)), (12.9, 0.30), color="#555555")
    lm.annotate(ax, "too little", (xu, npdf(xu, m1, s1)), (13.5, 0.15), color="#555555")
    ax = axs[1]
    cols = [lm.BLUE, lm.CORAL]
    for k in range(2):
        ax.fill_between(g, pi[k] * npdf(g, mu[k], sd[k]), color=cols[k], alpha=0.18, lw=0)
        ax.plot(g, pi[k] * npdf(g, mu[k], sd[k]), color=cols[k], lw=1.2, ls="--")
    ax.plot(g, (pi * npdf(g[:, None], mu, sd)).sum(1), color=lm.INK, lw=1.6)
    ax.set_title("(b) two hidden Gaussians: right shape", fontsize=8.5, loc="left", pad=3)
    ax.text(7.9, 0.2, "group 1", color=lm.BLUE,
            fontsize=8, ha="center")
    ax.text(13.9, 0.1, "group 2", color=lm.CORAL,
            fontsize=8, ha="center")
    lm.save(fig, __file__, "ch07_hook")


def fig_resp():
    pi = np.array([0.4, 0.6]); mu = np.array([-1.2, 1.5]); sd = np.array([0.8, 1.1])
    g = np.linspace(-4.2, 5.2, 700)
    comp = pi * npdf(g[:, None], mu, sd)
    p = comp.sum(1)
    R = comp / p[:, None]
    cols = [lm.BLUE, lm.CORAL]
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    for k in range(2):
        ax.fill_between(g, comp[:, k], color=cols[k], alpha=0.18, lw=0)
        ax.plot(g, comp[:, k], color=cols[k], lw=1.2, ls="--")
    ax.plot(g, p, color=lm.INK, lw=1.6)
    ax.text(-3.0, 0.13, "$\\pi_1\\mathcal{N}_1$", color=lm.BLUE, fontsize=8.5, ha="center")
    ax.text(4.0, 0.13, "$\\pi_2\\mathcal{N}_2$", color=lm.CORAL, fontsize=8.5, ha="center")
    ax.text(-0.5, 0.245, "$p(x)$", color=lm.INK, fontsize=8.5)
    ax.set_ylim(0, 0.3)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title("(a) a sum of weighted bumps", fontsize=8.5, loc="left", pad=3)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax = axs[1]
    ax.fill_between(g, 0, R[:, 0], color=lm.BLUE, alpha=0.3, lw=0)
    ax.fill_between(g, R[:, 0], 1, color=lm.CORAL, alpha=0.3, lw=0)
    ax.plot(g, R[:, 0], color=lm.INK, lw=1.2)
    ax.text(-2.6, 0.45, "$r_1(x)$", color=lm.BLUE, fontsize=9, ha="center")
    ax.text(2.9, 0.55, "$r_2(x)$", color=lm.CORAL, fontsize=9, ha="center")
    x0 = 0.6
    r0 = np.interp(x0, g, R[:, 0])
    ax.plot([x0, x0], [0, 1], color="#555555", lw=0.6, ls=":")
    ax.plot(x0, r0, "o", ms=3, color=lm.INK)
    ax.text(x0 + 0.15, r0 + 0.05, f"{r0:.2f}", fontsize=7.5)
    ax.set_ylim(0, 1); ax.set_xlabel("$x$", labelpad=1)
    ax.set_title("(b) responsibilities", fontsize=8.5, loc="left", pad=3)
    print(f"r1({x0}) = {r0:.3f}")
    ax = axs[2]
    m = np.array([-1.0, 1.5])
    for s, a in ((1.5, 0.35), (0.7, 0.6), (0.25, 1.0)):
        c = npdf(g[:, None], m, s)
        r1 = c[:, 0] / c.sum(1)
        ax.plot(g, r1, color=lm.ACCENT, lw=1.4, alpha=a, label=f"$\\sigma = {s}$")
    ax.axvline(m.mean(), color="#555555", lw=0.6, ls=":")
    ax.legend(loc="lower left", fontsize=7.3, handlelength=1.4, borderaxespad=0.2, labelspacing=0.25)
    ax.text(m.mean() + 0.15, 0.55, "midpoint\nof the\nmeans", fontsize=7.3, color="#555555")
    ax.set_ylim(0, 1.02); ax.set_xlabel("$x$", labelpad=1)
    ax.set_ylabel("$r_1(x)$", labelpad=1)
    ax.set_title("(c) shrink $\\sigma$: soft becomes hard", fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch07_resp")


if __name__ == "__main__":
    fig_hook()
    fig_resp()
