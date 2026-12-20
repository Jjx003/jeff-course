"""Ch08: compounding model error on the pendulum.

An ensemble of K = 5 small MLP dynamics models (each trained on its own
bootstrap resample of 1200 random-torque transitions) is rolled out open
loop and compared with the true pendulum.

ch08_compound : (a) one 10-second rollout with no torque, after a hard kick
                from the bottom (omega = 6.3 rad/s); (b) mean angle error and ensemble spread against the
                number of imagined steps (300 random starts and torques)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
models, (xs, us, ys) = C.train_pend_ensemble(5, 40, 30, seed=0, epochs=30)
print("training transitions:", len(xs))

# (a) one rollout
H = 200
x = np.array([[0.0, 6.3]])
xm = [x.copy() for _ in models]
true_th, mod_th = [x[0, 0]], [[z[0, 0]] for z in xm]
for k in range(H):
    x = C.pend_step(x, 0.0)
    xm = [m.step(z, 0.0) for m, z in zip(models, xm)]
    true_th.append(x[0, 0])
    for i, z in enumerate(xm):
        mod_th[i].append(z[0, 0])
true_th = np.unwrap(true_th)
mod_th = [np.unwrap(t) for t in mod_th]
tt = np.arange(H + 1) * C.DT
for i, t in enumerate(mod_th):
    print(f"model {i}: |error| at 1 s {abs(t[20]-true_th[20]):.3f}, 5 s {abs(t[100]-true_th[100]):.2f}, "
          f"max theta {t.max():.2f}")

# (b) error vs horizon
rng = np.random.default_rng(5)
M, HB = 300, 200
x0 = np.stack([rng.uniform(-np.pi, np.pi, M), rng.uniform(-4, 4, M)], 1)
U = rng.uniform(-C.UMAX, C.UMAX, (HB, M))
xt, xm = x0.copy(), [x0.copy() for _ in models]
err, spread = [], []
for k in range(HB):
    xt = C.pend_step(xt, U[k])
    xm = [m.step(z, U[k]) for m, z in zip(models, xm)]
    th = np.array([z[:, 0] for z in xm])
    err.append(np.abs(C.wrap(th - xt[:, 0])).mean())
    ref = th[0]
    dev = C.wrap(th - ref)                       # spread measured around one member
    spread.append(np.mean(np.std(dev, axis=0)))
err, spread = np.array(err), np.array(spread)
for k in (1, 5, 10, 20, 50, 100, 200):
    print(f"k={k:3d}: mean |angle error| {err[k-1]:.4f} rad, ensemble std {spread[k-1]:.4f}, "
          f"k*eps = {k*err[0]:.4f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
for i, t in enumerate(mod_th):
    a1.plot(tt, t, color=ACC, lw=0.9, alpha=0.75)
a1.plot(tt, true_th, color=lm.INK, lw=1.9)
for yy in (-np.pi, np.pi, 3 * np.pi):
    a1.axhline(yy, color=lm.GRAY, lw=0.6, ls=(0, (2, 2)))
a1.set_xlabel("time (s)")
a1.set_ylabel(r"angle $\theta$ (rad)")
a1.set_xlim(0, 10)
a1.set_title("(a) five learned models vs. reality", fontsize=8.5)
over = int(np.argmax([t.max() for t in mod_th]))
ko = int(np.argmax(mod_th[over] > np.pi))
n_over = sum(t.max() > np.pi for t in mod_th)
print("models that go over the top:", n_over, "; true max theta %.2f" % true_th.max())
lm.annotate(a1, "%d of 5 models say it goes over the top" % n_over, xy=(tt[ko], mod_th[over][ko]),
            xytext=(0.2, 9.7), color=ACC)
kk = 60
kk = int(np.argmin(true_th[:100]))
lm.annotate(a1, "the real pendulum falls back", xy=(tt[kk], true_th[kk]), xytext=(4.3, -4.9), color=lm.INK)
a1.set_ylim(-5.4, 11.6)
a1.set_yticks([-np.pi, 0, np.pi, 2 * np.pi, 3 * np.pi])
a1.set_yticklabels([r"$-\pi$", "0", r"$\pi$", r"$2\pi$", r"$3\pi$"])

k = np.arange(1, HB + 1)
a2.loglog(k, err, color=lm.CORAL, lw=1.8)
a2.loglog(k, spread, color=ACC, lw=1.4, ls=(0, (4, 2)))
a2.loglog(k, k * err[0], color=lm.GRAY, lw=0.8, ls=(0, (1, 2)))
a2.text(4.6, 4.6 * err[0] * 1.15, r"$k\,\varepsilon$", color="#6B7078", fontsize=8.5, ha="right")
lm.annotate(a2, "true error", xy=(25, err[24]), xytext=(3.2, 0.13), color=lm.CORAL)
lm.annotate(a2, "ensemble\ndisagreement", xy=(40, spread[39]), xytext=(45, 0.008), color=ACC)
a2.set_xlabel("imagined steps $k$")
a2.set_ylabel("mean angle error (rad)")
a2.set_xlim(1, HB)
a2.set_title("(b) error grows with the horizon", fontsize=8.5)
lm.save(fig, __file__, "ch08_compound")
