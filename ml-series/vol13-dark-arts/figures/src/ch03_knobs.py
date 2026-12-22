"""Ch 3: Adam's knobs on the organism, and what Adam sees inside.

Figures: ch03_hook (gradient norm vs step size), ch03_vhat (what Adam divides
by), ch03_knobs (eps / beta1 / beta2 sweeps), ch03_dimmer (|U| histograms),
ch03_spectra (singular values of candidate updates).
Experiment: ch03_lab.exp_knobs, cached in figures/data/ch03_knobs.json
(15 runs of the default organism: 3 seeds, 6 other eps, 3 beta1, 3 beta2).
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch03_lab as L  # noqa: E402
import lmstyle as lm  # noqa: E402

org = L.org
lm.setup(accent="9A6B12")
R = org.cached("ch03_knobs", L.exp_knobs)
runs = R["runs"]


def find(**kw):
    for r in runs:
        if r["variant"] == kw:
            return r
    raise KeyError(kw)


base = [find(seed=s) for s in (0, 1, 2)]
bvals = [r["final_val"] for r in base]
bmean, blo, bhi = float(np.mean(bvals)), min(bvals), max(bvals)
print("default seeds:", [f"{v:.4f}" for v in bvals], "mean %.4f sd %.4f" % (bmean, np.std(bvals, ddof=1)))

# ---------------------------------------------------------------- hook
r0 = base[0]
steps = np.arange(0, 600, 5)[:len(r0["grad_norm"])]
lrs = np.array([org.lr_at(L.BASE, int(s)) for s in steps])
gn = np.array(r0["grad_norm"])
ur = np.array(r0["update_rms"]) / lrs
fig, ax = lm.figure("text", aspect=0.5)
ax.plot(steps + 1, gn, color=lm.GRAY, lw=1.2)
ax.set_yscale("log"); ax.set_xlabel("step")
ax.set_ylabel("gradient norm", color=lm.GRAY)
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(steps + 1, ur, color=lm.ACCENT, lw=1.8)
ax2.set_yscale("log")
ax2.set_ylabel(r"step per weight $\div\,\eta$", color=lm.ACCENT)
lo, hi = gn[5:].min() / 1.6, gn.max() * 1.6
dec = np.log10(hi / lo)
mid = np.median(ur[10:])
ax.set_ylim(lo, hi)
ax2.set_ylim(mid / 10 ** (dec / 2), mid * 10 ** (dec / 2))
ax.set_xlim(0, 600)
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter  # noqa: E402
plain = FuncFormatter(lambda v, _: f"{v:g}")
for a, t in ((ax, [0.3, 0.5, 1, 2, 3]), (ax2, [0.1, 0.2, 0.3, 0.5, 1])):
    a.yaxis.set_major_locator(FixedLocator(t)); a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(plain)
print("hook: grad norm start %.2f, median after 100: %.3f, min %.3f max(after 50) %.3f; urms/lr median(after 50) %.3f range %.3f-%.3f"
      % (gn[0], np.median(gn[20:]), gn.min(), gn[10:].max(), np.median(ur[10:]), ur[10:].min(), ur[10:].max()))
print("hook: grad norm median steps 0-100: %.3f, 500-600: %.3f" % (np.median(gn[:20]), np.median(gn[-20:])))
print("batch-to-batch ratio of consecutive gn (sampled every 5): median %.2f, 90pct %.2f"
      % (np.median(np.abs(np.log(gn[11:] / gn[10:-1]))), np.percentile(np.abs(np.log(gn[11:] / gn[10:-1])), 90)))
lm.save(fig, __file__, "ch03_hook")

# ---------------------------------------------------------------- vhat
snaps = {s["step"]: s for s in R["internals"]}
edges = np.linspace(-12, 0, 97)
ctr = 0.5 * (edges[1:] + edges[:-1])
fig, ax = lm.figure("text", aspect=0.45)
cols = {50: lm.cmap()(0.4), 300: lm.cmap()(0.7), 600: lm.cmap()(1.0)}
for st, s in sorted(snaps.items()):
    h = np.array(s["sqrtv_hist"], float)
    h = h / h.sum() / (edges[1] - edges[0])
    ax.step(ctr, h, where="mid", color=cols[st], lw=1.4, label=f"step {st}")
    k = int(np.argmax(h))
    print("vhat step", st, "frac below eps:", {k2: round(v, 4) for k2, v in s["frac_below"].items()},
          "mode 10^%.2f" % ctr[k])
ymax = ax.get_ylim()[1]
for e in L.EPS_GRID[2:]:
    ax.axvline(np.log10(e), color=lm.GRAY, lw=0.7, ls=(0, (1, 2)))
    ax.text(np.log10(e), ymax * 1.03, rf"$\epsilon=10^{{{int(np.log10(e))}}}$", color=lm.GRAY, fontsize=7, ha="center", va="bottom")
ax.annotate("default\n" + r"$\epsilon=10^{-8}$" + "\nis off\nthe scale", xy=(-6.97, ymax * 0.35), xytext=(-6.88, ymax * 0.62),
            fontsize=7, color=lm.GRAY, va="center", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.8, connectionstyle="arc3,rad=0.3"))
ax.set_ylim(0, ymax * 1.13)
ax.set_xlim(-7, -1)
ax.set_xlabel(r"$\log_{10}\sqrt{\hat v}$  (per-coordinate RMS gradient)")
ax.set_ylabel("density")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))
lm.save(fig, __file__, "ch03_vhat")

# ---------------------------------------------------------------- knobs
KS = org.cached("ch03_knobs_seeds", L.exp_knobs_seeds)


def extra(ax, x, **kw):
    """Seeds 1 and 2 at one knob setting, as small open circles."""
    ys = [r["final_val"] for r in KS["runs"] if all(r["variant"].get(k) == v for k, v in kw.items())]
    ax.plot([x] * len(ys), ys, ls="none", marker="o", ms=3, mfc="white", mec=lm.ACCENT, mew=0.9)
    return ys


fig, axs = lm.figure("wide", aspect=0.32, ncols=3, sharey=True)
for ax in axs:
    ax.axhspan(blo, bhi, color=lm.GRAY, alpha=0.18, lw=0)
ax = axs[0]
eps = L.EPS_GRID
ev = [bvals[0] if e == 1e-8 else find(eps=e)["final_val"] for e in eps]
ax.plot(eps, ev, color=lm.ACCENT, marker="o", ms=3.5)
ax.plot([1e-8], [bvals[0]], marker="o", ms=7, mfc="white", mec=lm.ACCENT, mew=1.5)
print("eps 1e-4 seeds 1,2:", extra(ax, 1e-4, eps=1e-4))
ax.set_xscale("log"); ax.set_xlabel(r"$\epsilon$")
ax.set_title(r"(a) $\epsilon$", loc="left")
ax.set_ylabel("final validation loss")
print("eps sweep:", {f"{e:g}": round(v, 4) for e, v in zip(eps, ev)})
for ax, key, vals, title in ((axs[1], "beta1", [0.0, 0.5, 0.9, 0.98], r"(b) $\beta_1$"),
                             (axs[2], "beta2", [0.8, 0.95, 0.99, 0.999], r"(c) $\beta_2$")):
    dflt = 0.9 if key == "beta1" else 0.95
    yv = [bvals[0] if b == dflt else find(**{key: b})["final_val"] for b in vals]
    mem = [1 / (1 - b) for b in vals]
    ax.plot(mem, yv, color=lm.ACCENT, marker="o", ms=3.5)
    ax.plot([1 / (1 - dflt)], [bvals[0]], marker="o", ms=7, mfc="white", mec=lm.ACCENT, mew=1.5)
    b = 0.0 if key == "beta1" else 0.999
    print(key, b, "seeds 1,2:", extra(ax, 1 / (1 - b), **{key: b}))
    ax.set_xscale("log")
    ax.set_xticks(mem); ax.set_xticklabels([f"{b:g}" for b in vals])
    ax.minorticks_off()
    ax.set_xlabel(key.replace("beta", r"$\beta_") + "$" + r"   (memory $1/(1-\beta)$: log scale)")
    ax.set_title(title, loc="left")
    print(key, {b: round(v, 4) for b, v in zip(vals, yv)})
fig.tight_layout(w_pad=0.6)
lm.save(fig, __file__, "ch03_knobs")

# ---------------------------------------------------------------- dimmer
edges = np.linspace(0, 2, 81)
ctr = 0.5 * (edges[1:] + edges[:-1])
fig, ax = lm.figure("text", aspect=0.45)
for st, s in sorted(snaps.items()):
    h = np.array(s["ratio_hist"], float)
    h = h / s["n"] / (edges[1] - edges[0])
    ax.step(ctr, h, where="mid", color=cols[st], lw=1.5, label=f"step {st}")
    print("dimmer step", st, "rms(U) %.3f mean|U| %.3f frac>1 %.4f" % (s["ratio_rms"], s["ratio_mean_abs"], h[ctr > 1].sum() * (edges[1] - edges[0])))
ax.axvline(1, color=lm.GRAY, lw=0.8, ls=(0, (1, 2)))
ax.set_yscale("log")
ax.set_xlim(0, 1.15)
ax.set_xlabel(r"$|U|$, size of the Adam direction for one coordinate")
ax.set_ylabel("density (log)")
ax.legend(loc="upper right")
lm.save(fig, __file__, "ch03_dimmer")

# ---------------------------------------------------------------- spectra
s300 = snaps[300]["spectra"]
fig, axs = lm.figure("text", aspect=0.45, ncols=2, sharey=True)
style = {"momentum": (lm.CORAL, "momentum $\\mathbf{M}$"), "adam": (lm.ACCENT, "Adam direction"),
         "sign": (lm.PURPLE, "sign$(\\mathbf{M})$"), "muon": (lm.BLUE, "Newton–Schulz$(\\mathbf{M})$")}
for ax, key, title in ((axs[0], "b1.fc", "(a) MLP in, block 2"), (axs[1], "b1.qkv", "(b) attention $QKV$, block 2")):
    for name, (c, lab) in style.items():
        sv = np.array(s300[key][name])
        ax.plot(np.arange(1, len(sv) + 1), sv / sv[0], color=c, lw=1.6, label=lab)
        print("spectra", key, name, "sv1/sv10 %.1f sv1/svlast %.1f" % (sv[0] / sv[9], sv[0] / sv[-1]))
    ax.set_yscale("log"); ax.set_xlabel("singular value index")
    ax.set_title(title, loc="left")
axs[0].set_ylabel(r"$\sigma_i/\sigma_1$")
axs[0].legend(loc="lower left", fontsize=7)
fig.tight_layout(w_pad=0.6)
lm.save(fig, __file__, "ch03_spectra")
