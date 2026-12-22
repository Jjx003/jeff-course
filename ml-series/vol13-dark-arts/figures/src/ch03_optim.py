"""Ch 3: AdamW vs sign descent vs Muon on the organism (learning-rate sweeps).

Figures: ch03_sign (AdamW vs sign descent), ch03_muon (all three).
Experiments: ch03_lab.exp_adam_lr / exp_sign / exp_muon, plus the default
seeds from exp_knobs (cached JSON).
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
K = org.cached("ch03_knobs", L.exp_knobs)
A = org.cached("ch03_adam_lr", L.exp_adam_lr)
S = org.cached("ch03_sign", L.exp_sign)
M = org.cached("ch03_muon", L.exp_muon)
A2 = org.cached("ch03_adam_more", L.exp_adam_more)
S2 = org.cached("ch03_sign_hi", L.exp_sign_hi)
M2 = org.cached("ch03_muon_hi", L.exp_muon_hi)


def table(res, extra=()):
    """lr -> list of (seed, final_val, run)."""
    out = {}
    for r in list(res["runs"]) + list(extra):
        v = r["variant"]
        out.setdefault(v.get("lr", 3e-3), []).append((v.get("seed", 0), r["final_val"], r))
    return out


adam_extra = [r for r in K["runs"] if r["variant"] in ({"seed": 0}, {"seed": 1}, {"seed": 2})]
for r in adam_extra:
    r["variant"] = dict(r["variant"], lr=3e-3)
TAB = {"AdamW": (table(A, adam_extra + A2["runs"]), lm.ACCENT), "sign": (table(S, S2["runs"]), lm.PURPLE),
       "Muon": (table(M, M2["runs"]), lm.BLUE)}


def sweep(ax, name, label_pos):
    tab, c = TAB[name]
    lrs = sorted(tab)
    y0 = [next((v for s, v, _ in tab[x] if s == 0), np.nan) for x in lrs]
    y0 = [v if np.isfinite(v) and v < 3.5 else np.nan for v in y0]
    ax.plot(lrs, y0, color=c, marker="o", ms=3.5, lw=1.6)
    for x in lrs:
        others = [v for sd, v, _ in tab[x] if sd != 0 and v < 3.5]
        ax.plot([x] * len(others), others, ls="none", marker="o", ms=2.6, mfc="white", mec=c, mew=0.9)
    best = min((x for x in lrs if len(tab[x]) >= 3), key=lambda x: np.mean([v for _, v, _ in tab[x]]), default=None)
    if best is not None:
        vs = [v for _, v, _ in tab[best]]
        ax.plot([best, best], [min(vs), max(vs)], color=c, lw=4, alpha=0.45, solid_capstyle="butt")
        print(f"{name}: best lr {best:g}, seeds {[round(v, 4) for v in vs]}, mean {np.mean(vs):.4f}, sd {np.std(vs, ddof=1):.4f}")
    print(f"{name} sweep seed0:", {f"{x:g}": (round(v, 4) if np.isfinite(v) else None) for x, v in zip(lrs, y0)})
    ax.text(*label_pos, name, color=c, fontsize=8.5)
    return best


def curve(ax, name, lr):
    tab, c = TAB[name]
    rs = [r for s, v, r in tab[lr]]
    for r in rs:
        ax.plot(r["eval_step"], r["val_loss"], color=c, lw=0.6, alpha=0.5)
    ax.plot(rs[0]["eval_step"], np.mean([r["val_loss"] for r in rs], axis=0), color=c, lw=1.8)


fig, axs = lm.figure("wide", aspect=0.34, ncols=2)
ax = axs[0]
bA = sweep(ax, "AdamW", (5e-3, 2.33))
bS = sweep(ax, "sign", (2.6e-4, 2.33))
ax.set_xscale("log"); ax.set_xlabel(r"peak learning rate $\eta$"); ax.set_ylabel("final validation loss")
ax.set_title("(a) learning-rate sweeps", loc="left")
ax = axs[1]
curve(ax, "AdamW", bA); curve(ax, "sign", bS)
ax.text(390, 2.37, rf"sign, $\eta={bS * 1e3:g}\times10^{{-3}}$", color=lm.PURPLE, fontsize=8)
ax.text(60, 2.2, rf"AdamW, $\eta={bA * 1e3:g}\times10^{{-3}}$", color=lm.ACCENT, fontsize=8)
ax.set_xlabel("step"); ax.set_ylabel("validation loss")
ax.set_title("(b) at each one's best rate, seeds 0–2", loc="left")
fig.tight_layout(w_pad=1.5)
# update size per unit lr at the end of seed-0 default runs
for name in ("AdamW", "sign", "Muon"):
    tab, _ = TAB[name]
    for x in sorted(tab):
        r = next((r for s, v, r in tab[x] if s == 0), None)
        if r is None:
            continue
        u = np.array(r["update_rms"]); st = np.arange(0, 600, 5)[:len(u)]
        lr = np.array([org.lr_at(L.BASE.replace(lr=x), int(s)) for s in st])
        print(f"  {name} lr={x:g}: median update rms / lr (steps 50-500) = {np.median((u / lr)[10:100]):.3f}")
lm.save(fig, __file__, "ch03_sign")

fig, ax = lm.figure("text", aspect=0.55)
sweep(ax, "AdamW", (1.15e-2, 1.96))
sweep(ax, "Muon", (2.2e-2, 1.78))
sweep(ax, "sign", (2.6e-4, 2.30))
ax.set_xscale("log"); ax.set_xlabel(r"peak learning rate $\eta$"); ax.set_ylabel("final validation loss")
lm.save(fig, __file__, "ch03_muon")
