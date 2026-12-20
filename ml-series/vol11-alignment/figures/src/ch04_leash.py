"""Ch 4: why the leash -- the KL-regularised optimum as beta shrinks.

Synthetic 1-D "response space" u (a stand-in for all possible responses,
discretised to 1,200 points). Reference policy: pi_ref(u) ~ N(0, 1).
Proxy (reward-model) score r(u): a genuine broad peak at u = 1.3 plus a
narrow spurious peak at u = 5.6, far out where pi_ref has almost no mass
(the reward model's blind spot). Gold (true) reward g(u): the same genuine
peak, but responses beyond u ~ 4.3 are actually bad.
For each beta, the policy maximising E_pi[r] - beta KL(pi || pi_ref) is
computed exactly on the grid (it is pi_ref * exp(r / beta), renormalised,
as Chapter 5 derives; checked here against plain gradient ascent).
(a) the world; (b) the optimal policy for four leash lengths;
(c) expected proxy and gold reward against KL(pi_beta || pi_ref).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
u = np.linspace(-3.5, 8, 1200)
lp = -u ** 2 / 2
pref = np.exp(lp - lp.max()); pref /= pref.sum()
gen = 1.4 * np.exp(-(u - 1.3) ** 2 / (2 * 0.9 ** 2))
r = gen + 3.2 * np.exp(-(u - 5.6) ** 2 / (2 * 0.3 ** 2))
g = gen - 2.5 / (1 + np.exp(-(u - 4.3) / 0.35))


def opt(b):
    w = np.log(pref) + r / b
    p = np.exp(w - w.max())
    return p / p.sum()


def check(b, steps=20000):
    z = np.log(pref).copy()
    for _ in range(steps):
        p = np.exp(z - z.max()); p /= p.sum()
        f = r - b * np.log(p / pref)
        z += 2.0 * p * (f - p @ f) / p.max()
    p = np.exp(z - z.max()); p /= p.sum()
    return np.abs(p - opt(b)).max()


assert check(0.5) < 1e-6
betas = np.geomspace(5, 0.04, 400)
KL, ER, EG = [], [], []
for b in betas:
    p = opt(b)
    KL.append(np.sum(p * np.log(p / pref))); ER.append(p @ r); EG.append(p @ g)
KL, ER, EG = map(np.array, (KL, ER, EG))
show = [1.0, 0.3, 0.12, 0.07]
for b in show:
    p = opt(b)
    print(f"beta={b}: KL={np.sum(p*np.log(p/pref)):.2f} E[r]={p@r:.2f} E[g]={p@g:.2f} mass>4: {p[u>4].sum():.2f}")
j = EG.argmax()
print("gold peak", EG[j].round(3), "at KL", KL[j].round(2), "beta", betas[j].round(3))

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
gs = fig.add_gridspec(4, 3, width_ratios=[1.05, 0.85, 1.1], wspace=0.42, hspace=0.25)
a1 = fig.add_subplot(gs[:, 0])
a1.fill_between(u, -3.0, pref / pref.max() * 1.1 - 3.0, color=lm.GRAY, alpha=0.18, lw=0)
a1.plot(u, pref / pref.max() * 1.1 - 3.0, color=lm.GRAY, lw=1.0)
a1.text(-0.05, -1.7, r"$\pi_{\mathrm{ref}}$", color="#555555", fontsize=8.5, ha="center")
a1.plot(u, r, color=lm.PURPLE, lw=1.7)
a1.plot(u, g, color=lm.GREEN, lw=1.7)
a1.text(1.3, 1.6, "both agree", fontsize=7.2, color=lm.INK, ha="center", va="bottom")
a1.text(5.9, 3.3, "reward model", color=lm.PURPLE, fontsize=7.5, ha="left", va="center")
a1.text(6.3, -1.95, "gold", color=lm.GREEN, fontsize=7.5, ha="left")
lm.annotate(a1, "blind\nspot", xy=(5.85, 1.4), xytext=(6.5, 0.5), color=lm.PURPLE)
a1.set_xlim(-3.5, 8); a1.set_ylim(-3.2, 4.0)
a1.set_yticks([-2, 0, 2]); a1.set_xticks([])
a1.set_xlabel("response space $y$")
a1.set_ylabel("score")
a1.set_title("(a) the world", loc="left", fontsize=8.5)

cols = [lm.ACCENT, lm.ACCENT, lm.CORAL, lm.CORAL]
for i, (b, c) in enumerate(zip(show, cols)):
    a = fig.add_subplot(gs[i, 1])
    p = opt(b)
    d = p / (u[1] - u[0])
    a.fill_between(u, 0, pref / (u[1] - u[0]), color=lm.GRAY, alpha=0.15, lw=0)
    a.fill_between(u, 0, d, color=c, alpha=0.35, lw=0)
    a.plot(u, d, color=c, lw=1.1)
    a.set_xlim(-3.5, 8); a.set_ylim(0, d.max() * 1.15)
    a.set_yticks([]); a.set_xticks([])
    a.spines["left"].set_visible(False)
    a.text(0.01, 0.88, rf"$\beta={b:g}$", transform=a.transAxes, fontsize=7.5,
           ha="left", va="top", color=c)
    if i == 0:
        a.set_title(r"(b) the best policy $\pi_\beta$", loc="left", fontsize=8.5)
    if i == 3:
        a.set_xlabel("response space $y$")

a3 = fig.add_subplot(gs[:, 2])
a3.plot(KL, ER, color=lm.PURPLE, lw=1.7)
a3.plot(KL, EG, color=lm.GREEN, lw=1.7)
for b, c in zip(show, cols):
    p = opt(b); k = np.sum(p * np.log(p / pref))
    a3.plot([k], [p @ g], "o", ms=3.5, color=c, zorder=5)
    a3.plot([k], [p @ r], "o", ms=3.5, color=c, zorder=5)
a3.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
a3.text(19.5, ER[-1], "reward\nmodel", color=lm.PURPLE, fontsize=7.3, va="center")
a3.text(19.5, EG[-1], "gold", color=lm.GREEN, fontsize=7.3, va="center")
lm.annotate(a3, "leash too long:\nthe policy jumps\nto the blind spot", xy=(10.5, -1.0),
            xytext=(1.2, -2.9), color=lm.CORAL)
lm.annotate(a3, "best gold", xy=(KL[j], EG[j]), xytext=(2.5, 3.2), color=lm.GREEN)
a3.set_xlim(0, 23); a3.spines["bottom"].set_bounds(0, 19)
a3.set_ylim(-3.2, 4.0)
a3.set_xticks([0, 5, 10, 15])
a3.set_xlabel(r"KL$(\pi_\beta\,\Vert\,\pi_{\mathrm{ref}})$ (nats)")
a3.set_ylabel("expected score")
a3.set_title("(c) shrinking $\\beta$", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_leash")
