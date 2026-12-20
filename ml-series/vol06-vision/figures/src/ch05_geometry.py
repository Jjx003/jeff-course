"""Chapter 5: the geometry behind adversarial examples (no network needed).

  ch05_linearity.pdf  How far a linear unit's output moves under a perturbation
                      of size epsilon per pixel: worst case (eps * sign(w)) grows
                      like D, random +-eps noise like sqrt(D).  Computed by
                      sampling w ~ N(0, 0.01^2) in each dimension D.
  ch05_balls.pdf      Maximising g.eta over the L2 ball and over the L-infinity
                      ball (the box): the best box point is a corner, eps*sign(g).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

lm.setup(accent="AF601A")
ACC = lm.ACCENT

# ---------------------------------------------------------------- linearity
eps, sigma = 1 / 255, 0.01
rng = np.random.default_rng(0)
Ds = np.unique(np.logspace(1, 6, 26).astype(int))
adv, rnd = [], []
for D in Ds:
    w = rng.normal(0, sigma, D)
    adv.append(eps * np.abs(w).sum())                      # eps * ||w||_1
    trials = 40 if D > 10 ** 5 else 200
    pushes = [eps * (w * rng.choice([-1.0, 1.0], D)).sum() for _ in range(trials)]
    rnd.append(np.sqrt(np.mean(np.square(pushes))))         # typical (RMS) shift
adv, rnd = np.array(adv), np.array(rnd)
D0 = 150528
w0 = rng.normal(0, sigma, D0)
a_im, r_im = eps * np.abs(w0).sum(), eps * np.linalg.norm(w0)
for D1 in (784, 3072, 150528):
    w = rng.normal(0, sigma, D1)
    print(f"D={D1}: eps*||w||_1 = {eps*np.abs(w).sum():.3f}, eps*||w||_2 = {eps*np.linalg.norm(w):.4f}, "
          f"ratio {np.abs(w).sum()/np.linalg.norm(w):.1f}, sqrt(2D/pi) = {np.sqrt(2*D1/np.pi):.1f}")

fig, ax = lm.figure("text", aspect=0.56)
ax.loglog(Ds, adv, color=lm.CORAL, lw=2)
ax.loglog(Ds, rnd, color=lm.GRAY, lw=2)
for D1, lab, yy in [(784, "MNIST (784)", 6), (3072, "CIFAR-10 (3,072)", 2.2), (150528, "ImageNet\n(150,528)", 0.5)]:
    ax.axvline(D1, color="#CCCCCC", lw=0.7, ls=":", zorder=0)
    ax.text(D1 / 1.15, yy, lab, fontsize=7, color="#888888", va="top", ha="right")
ax.text(14, 0.011, "worst case, $\\boldsymbol{\\delta}=\\epsilon\\,\\mathrm{sign}(\\mathbf{w})$:\nshift $=\\epsilon\\|\\mathbf{w}\\|_1\\propto D$",
        color=lm.CORAL, fontsize=8, ha="left")
ax.text(4000, 1.3e-4, "random $\\pm\\epsilon$ noise:\ntypical shift $=\\epsilon\\|\\mathbf{w}\\|_2\\propto\\sqrt{D}$",
        color=lm.GRAY, fontsize=8, ha="left")
ax.annotate("", xy=(D0, a_im), xytext=(D0, r_im),
            arrowprops=dict(arrowstyle="<->", color=ACC, lw=0.9, shrinkA=1, shrinkB=1))
ax.text(D0 * 1.25, np.sqrt(a_im * r_im), f"$\\times${a_im / r_im:.0f}", color=ACC, fontsize=8, ha="left",
        va="center")
ax.set_xlabel("number of input dimensions $D$")
ax.set_ylabel("shift in the unit's output $\\mathbf{w}^{\\mathsf{T}}\\boldsymbol{\\delta}$")
ax.set_xlim(10, 1.2e6); ax.set_ylim(5e-5, 20)
lm.save(fig, __file__, "ch05_linearity")

# ---------------------------------------------------------------- balls
g = np.array([1.0, 0.45])
e = 1.0
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15))
for k, ax in enumerate(axs):
    ax.set_aspect("equal")
    ax.set_xlim(-1.75, 1.95); ax.set_ylim(-1.55, 1.6)
    ax.axis("off")
    ax.plot([-1.6, 1.8], [0, 0], color="#BBBBBB", lw=0.6); ax.plot([0, 0], [-1.45, 1.5], color="#BBBBBB", lw=0.6)
    # contours of the linear objective g . eta (lines perpendicular to g)
    perp = np.array([-g[1], g[0]]) / np.linalg.norm(g)
    gh = g / np.linalg.norm(g)
    for c in np.linspace(-1.6, 1.6, 9):
        p0 = c * gh
        pts = np.array([p0 - 3 * perp, p0 + 3 * perp])
        ax.plot(pts[:, 0], pts[:, 1], color=lm.GOLD, lw=0.6, alpha=0.55, zorder=0)
    if k == 0:
        ax.add_patch(Circle((0, 0), e, fc=lm.BLUE, alpha=0.12, ec=lm.BLUE, lw=1.0))
        best = e * gh
        ax.set_title("(a) $\\|\\boldsymbol{\\delta}\\|_2\\leq\\epsilon$: a disc", fontsize=8.5)
        lab = "$\\epsilon\\,\\mathbf{g}/\\|\\mathbf{g}\\|_2$"
    else:
        ax.add_patch(Rectangle((-e, -e), 2 * e, 2 * e, fc=lm.BLUE, alpha=0.12, ec=lm.BLUE, lw=1.0))
        best = e * np.sign(g)
        ax.set_title("(b) $\\|\\boldsymbol{\\delta}\\|_\\infty\\leq\\epsilon$: a box", fontsize=8.5)
        lab = "$\\epsilon\\,\\mathrm{sign}(\\mathbf{g})$"
    ax.annotate("", xy=0.75 * gh, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.1))
    ax.text(0.78 * gh[0] - 0.02, 0.78 * gh[1] - 0.2, "$\\mathbf{g}$", fontsize=9)
    ax.plot(*best, "o", color=lm.CORAL, ms=5.5, zorder=5)
    off = (0.17, -0.02) if k == 0 else (0.07, 0.1)
    ax.text(best[0] + off[0], best[1] + off[1], lab, color=lm.CORAL, fontsize=8.5)
    c = best @ gh
    pts = np.array([c * gh - 3 * perp, c * gh + 3 * perp])
    ax.plot(pts[:, 0], pts[:, 1], color=lm.CORAL, lw=1.0, alpha=0.9, zorder=1)
lm.save(fig, __file__, "ch05_balls")
