"""Chapter 6: batch size, learning rate and the critical batch size.
Synthetic linear regression (a stand-in for a network near a minimum):
x ~ N(0, diag(lambda)), D = 20 curvatures lambda_i log-spaced in [0.01, 1],
targets y = w*.x + noise (std 1). Minibatch SGD from a fixed start whose
excess loss is 1 (shared equally by the 20 directions); target: excess loss below 0.02. For each batch size B,
a log grid of learning rates, 8 seeds each; 'steps' = median number of steps
to reach the target at the best learning rate on the grid.
(a) best learning rate vs B; (b) steps vs B; (c) examples seen (B x steps).
Dashed in (b), (c): the fit S = S_min (1 + B_crit / B), E = E_min (1 + B / B_crit)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
D = 20
lam = np.geomspace(0.01, 1.0, D)
sig = 1.0
e0 = np.sqrt(2.0 / (D * lam))                        # excess loss 1, shared equally by the 20 directions
TARGET, MAXSTEPS, SEEDS = 0.02, 20000, 8
BS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
ETAS = np.geomspace(0.002, 1.8, 40)


def steps_to_target(B):
    R = len(ETAS) * SEEDS
    eta = np.repeat(ETAS, SEEDS)[:, None]
    E = np.tile(e0, (R, 1))
    rng = np.random.default_rng(B)
    hit = np.full(R, np.nan)
    live = np.arange(R)
    for k in range(1, MAXSTEPS + 1):
        n = len(live)
        X = rng.standard_normal((n, B, D)) * np.sqrt(lam)
        xi = sig * rng.standard_normal((n, B))
        r = np.einsum("rbd,rd->rb", X, E[live]) - xi
        G = np.einsum("rbd,rb->rd", X, r) / B
        E[live] -= eta[live] * G
        L = 0.5 * np.sum(lam * E[live] ** 2, 1)
        done = L < TARGET
        bad = ~np.isfinite(L) | (L > 1e4)
        hit[live[done]] = k
        hit[live[bad]] = np.inf
        live = live[~(done | bad)]
        first = np.nanmin(np.where(np.isfinite(hit), hit, np.nan)) if np.any(np.isfinite(hit)) else np.inf
        if k > 3 * first:                     # too slow to be the best learning rate: stop
            break
        if len(live) == 0:
            break
    hit[np.isnan(hit)] = np.inf
    med = np.median(hit.reshape(len(ETAS), SEEDS), 1)
    i = np.argmin(med)
    return ETAS[i], med[i]


res = np.array([steps_to_target(B) for B in BS])
best_eta, S = res[:, 0], res[:, 1]
for B, e, s in zip(BS, best_eta, S):
    print(f"B={B:5d} best eta={e:.3g} steps={s:g} examples={B*s:g}")
# fit S = S_min + S_min*B_crit / B (linear least squares in 1/B, relative weights)
A = np.c_[np.ones_like(S), 1.0 / BS] / S[:, None]
coef = np.linalg.lstsq(A, np.ones_like(S), rcond=None)[0]
S_min, Bc = coef[0], coef[1] / coef[0]
print(f"fit: S_min={S_min:.1f}  B_crit={Bc:.1f}  E_min={S_min*Bc:.0f}")

fig, axes = lm.figure("wide", aspect=0.33, ncols=3, gridspec_kw=dict(wspace=0.55))
bb = np.geomspace(0.8, 1400, 200)
a = axes[0]
a.loglog(BS, best_eta, "o", color=lm.ACCENT, ms=3.6)
c0 = np.exp(np.mean(np.log(best_eta[:3] / BS[:3])))
a.loglog(bb[bb < 40], c0 * bb[bb < 40], color=lm.CORAL, lw=1.0, ls=(0, (3, 2)))
a.axhline(2 / lam.max(), color=lm.GRAY, lw=0.8, ls=":")
a.text(1.0, 2.6, "stability limit $2/\\lambda_{\\max}$", fontsize=7, color="#5f646c")
a.text(2.2, 0.035, "$\\eta \\propto B$", color=lm.CORAL, fontsize=8)
a.set_ylim(0.005, 6)
a.set_xlabel("batch size $B$"); a.set_ylabel("best learning rate")
a.set_title("(a) best $\\eta$", loc="left")

b = axes[1]
b.loglog(BS, S, "o", color=lm.ACCENT, ms=3.6)
b.loglog(bb, S_min * (1 + Bc / bb), color=lm.ACCENT, lw=0.9, ls=(0, (4, 2)))
b.loglog(bb[bb < 60], S[0] * BS[0] / bb[bb < 60], color=lm.CORAL, lw=1.0, ls=(0, (3, 2)))
b.axhline(S_min, color=lm.GRAY, lw=0.7, ls=":")
b.set_ylim(S_min * 0.7, None)
b.text(1.1, S_min * 0.8, "$S_{\\min}$", color="#5f646c", fontsize=8)
b.text(Bc * 1.25, 1150, "perfect scaling:\nsteps $\\propto 1/B$", color=lm.CORAL, fontsize=7.5)
b.set_xlabel("batch size $B$"); b.set_ylabel("steps to reach target")
b.set_title("(b) steps", loc="left")

c = axes[2]
E = BS * S
c.loglog(BS, E, "o", color=lm.ACCENT, ms=3.6)
c.loglog(bb, S_min * Bc * (1 + bb / Bc), color=lm.ACCENT, lw=0.9, ls=(0, (4, 2)))
c.axhline(S_min * Bc, color=lm.GRAY, lw=0.7, ls=":")
c.set_ylim(S_min * Bc * 0.6, None)
c.text(1.2, S_min * Bc * 0.72, "$E_{\\min}$", color="#5f646c", fontsize=8)
c.axvline(Bc, color=lm.GOLD, lw=0.9)
c.text(Bc / 1.2, E.max() * 0.5, f"$B_{{\\mathrm{{crit}}}}\\approx {Bc:.0f}$", color="#a8781a", fontsize=8, ha="right")
b.axvline(Bc, color=lm.GOLD, lw=0.9)
c.set_xlabel("batch size $B$"); c.set_ylabel("examples processed")
c.set_title("(c) examples", loc="left")
for ax in axes:
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
lm.save(fig, __file__, "ch06_batch")
