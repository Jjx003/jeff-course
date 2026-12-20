"""Ch08: the reality gap and domain randomisation.

Task: bring a cart from x = 1 to rest at x = 0 with a force u (|u| <= 20),
using a linear feedback policy u = -kp x - kd v. Dynamics (dt = 0.02 s,
3 s): v' = v + dt (u(t - delay) / m), x' = x + dt v'. Cost: the time
average of x^2 over the episode (lower is better).
The "simulator" has m = 1 and no delay. Two ways to choose (kp, kd) by grid
search:
  * nominal: minimise the cost in the simulator as it is;
  * randomised: minimise the average cost over simulators with
    m ~ U[0.5, 2] and delay ~ U{0, ..., 6} steps (0 to 0.12 s).
Both gain pairs are then tested on "real" carts whose mass and delay differ.

ch08_sim2real : (a) cost against actuator delay (m = 1); (b) the cart's
                position over time on a "real" cart with m = 1.3 and a
                0.1 s delay
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
DT, T, UMAX = 0.02, 150, 20.0


def cost(kp, kd, m, delay):
    """kp, kd: arrays of the same shape (vectorised over gain pairs)."""
    kp, kd = np.asarray(kp, float), np.asarray(kd, float)
    x, v = np.ones_like(kp), np.zeros_like(kp)
    buf = [np.zeros_like(kp)] * delay
    J = np.zeros_like(kp)
    for t in range(T):
        u = np.clip(-kp * x - kd * v, -UMAX, UMAX)
        buf.append(u)
        ua = buf.pop(0)
        v = v + DT * ua / m
        x = x + DT * v
        J += x ** 2
    return np.minimum(J / T, 10.0)            # cap runaway episodes for plotting


KP, KD = np.meshgrid(np.geomspace(1, 2000, 90), np.geomspace(0.1, 200, 90))
nom = cost(KP, KD, 1.0, 0)
i = np.unravel_index(np.argmin(nom), nom.shape)
gn = (KP[i], KD[i])
masses = np.linspace(0.5, 2.0, 7)
delays = range(0, 7)
rnd = np.mean([cost(KP, KD, m, d) for m in masses for d in delays], 0)
j = np.unravel_index(np.argmin(rnd), rnd.shape)
gr = (KP[j], KD[j])
print(f"nominal gains kp={gn[0]:.0f}, kd={gn[1]:.1f}: sim cost {nom[i]:.4f}")
print(f"randomised gains kp={gr[0]:.0f}, kd={gr[1]:.1f}: sim cost {cost(gr[0], gr[1], 1.0, 0):.4f}, "
      f"average over randomised sims {rnd[j]:.4f}")

dl = np.arange(0, 9)
cn_d = [float(cost(gn[0], gn[1], 1.0, d)) for d in dl]
cr_d = [float(cost(gr[0], gr[1], 1.0, d)) for d in dl]
ms = np.linspace(0.3, 2.5, 45)
cn_m = [float(cost(gn[0], gn[1], m, 3)) for m in ms]
cr_m = [float(cost(gr[0], gr[1], m, 3)) for m in ms]
for d in dl:
    print(f"delay {d*DT*1000:3.0f} ms: nominal {cn_d[d]:.4f}  randomised {cr_d[d]:.4f}")
for m in (0.5, 1.0, 1.5, 2.0):
    k = int(np.argmin(abs(ms - m)))
    print(f"mass {m}: nominal {cn_m[k]:.4f}  randomised {cr_m[k]:.4f}  (delay 60 ms)")



def traj(kp, kd, m, delay):
    x, v, buf, xs = 1.0, 0.0, [0.0] * delay, [1.0]
    for t in range(T):
        u = float(np.clip(-kp * x - kd * v, -UMAX, UMAX))
        buf.append(u)
        v += DT * buf.pop(0) / m
        x += DT * v
        xs.append(x)
    return np.array(xs)


fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw=dict(wspace=0.3))
a1.axvspan(0, 120, color=ACC, alpha=0.07, lw=0)
a1.semilogy(dl * DT * 1000, cn_d, "-o", color=lm.CORAL, ms=3.5, lw=1.6)
a1.semilogy(dl * DT * 1000, cr_d, "-o", color=ACC, ms=3.5, lw=1.6)
a1.text(52, 3.2, "delays seen in\nrandomised training", color=ACC, fontsize=7.2, ha="center",
        va="center")
lm.annotate(a1, "tuned on the\nnominal simulator", xy=(80, 0.38), xytext=(4, 0.9), color=lm.CORAL)
a1.text(162, 0.062, "tuned on randomised\nsimulators", color=ACC, fontsize=7.4, ha="right", va="top")
a1.set_xlabel("actuator delay in the real system (ms)")
a1.set_ylabel("cost on the real system\n(mean $x^2$, log scale)")
a1.set_title("(a) cost as the delay grows", fontsize=8.5)
a1.set_xlim(-5, 165)
a1.set_ylim(0.03, 8)
tt = np.arange(T + 1) * DT
xn, xr = traj(gn[0], gn[1], 1.3, 5), traj(gr[0], gr[1], 1.3, 5)
xs_n = traj(gn[0], gn[1], 1.0, 0)
print("real cart (m=1.3, 100 ms): cost nominal %.3f, randomised %.3f" %
      (np.mean(xn[1:] ** 2), np.mean(xr[1:] ** 2)))
a2.axhline(0, color=lm.GRAY, lw=0.6)
a2.plot(tt, xs_n, color=lm.CORAL, lw=1.0, ls=(0, (3, 2)), alpha=0.8)
a2.plot(tt, xn, color=lm.CORAL, lw=1.6)
a2.plot(tt, xr, color=ACC, lw=1.6)
lm.annotate(a2, "nominal gains\nin the simulator", xy=(0.26, xs_n[13]), xytext=(0.08, 1.22), color=lm.CORAL)
lm.annotate(a2, "the same gains\non the real cart", xy=(1.62, xn[81]), xytext=(1.95, 1.15), color=lm.CORAL)
lm.annotate(a2, "randomised gains\non the real cart", xy=(0.9, xr[45]), xytext=(1.22, -0.72), color=ACC)
a2.set_xlabel("time (s)")
a2.set_ylabel("position $x$")
a2.set_xlim(0, T * DT)
a2.set_ylim(-1.5, 1.65)
a2.set_title("(b) a real cart: mass 1.3, delay 100 ms", fontsize=8.5)
lm.save(fig, __file__, "ch08_sim2real")
