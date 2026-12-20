"""Ch06: the surrogate objective is only trustworthy near the old policy.

Short corridor (as in ch06_corridor.py), old policy P(right) = p_old = 0.3.
Everything is computed exactly from the Bellman equations (gamma = 1):
  true improvement   J(p) - J(p_old)
                     = sum_s eta_p(s) sum_a pi_p(a) A_old(s, a)   (checked)
  surrogate          L(p)     = sum_s eta_old(s) sum_a pi_p(a) A_old(s, a)
  clipped surrogate  Lclip(p) = sum_s eta_old(s) sum_a pi_old(a)
                                min(rho_a A_old(s,a), clip(rho_a, 0.8, 1.2) A_old(s,a)),
with eta(s) the expected number of visits to s per episode and
rho_a = pi_p(a)/pi_old(a).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

NEXT = {0: (1, 0), 1: (0, 2), 2: (3, 1)}     # (state after "right", after "left")


def P_of(p):
    return np.array([[1 - p, p, 0], [p, 0, 1 - p], [0, 1 - p, 0]])


def values(p):
    v = np.append(np.linalg.solve(np.eye(3) - P_of(p), -np.ones(3)), 0.0)
    q = np.array([[-1 + v[NEXT[s][0]], -1 + v[NEXT[s][1]]] for s in range(3)])
    return v[:3], q


def visits(p):
    return np.linalg.solve(np.eye(3) - P_of(p).T, np.array([1.0, 0, 0]))


J = lambda p: -2 * (2 - p) / (p * (1 - p))
p_old, eps = 0.3, 0.2
v_o, q_o = values(p_old); A = q_o - v_o[:, None]; eta_o = visits(p_old)
pi = lambda p: np.array([p, 1 - p])

ps = np.linspace(0.03, 0.97, 600)
true = J(ps) - J(p_old)
pdl = np.array([visits(p) @ (A @ pi(p)) for p in ps])
assert np.allclose(true, pdl), "performance-difference identity failed"
L = np.array([eta_o @ (A @ pi(p)) for p in ps])
Lc = []
for p in ps:
    rho = pi(p) / pi(p_old)
    tot = 0.0
    for s in range(3):
        for a in range(2):
            tot += eta_o[s] * pi(p_old)[a] * min(rho[a] * A[s, a],
                                                 np.clip(rho[a], 1 - eps, 1 + eps) * A[s, a])
    Lc.append(tot)
Lc = np.array(Lc)
lo, hi = max(p_old * (1 - eps), 1 - (1 - p_old) * (1 + eps)), min(p_old * (1 + eps), 1 - (1 - p_old) * (1 - eps))
print(f"ratios within 1 +- eps for p in [{lo:.3f}, {hi:.3f}]")
print(f"slope of L at p_old {np.gradient(L, ps)[np.abs(ps - p_old).argmin()]:.2f}, "
      f"true slope {np.gradient(true, ps)[np.abs(ps - p_old).argmin()]:.2f}")
for p in (0.36, 0.5, 0.6, 0.9):
    k = np.abs(ps - p).argmin()
    print(f"p={p}: true {true[k]:.2f}  surrogate {L[k]:.2f}  clipped {Lc[k]:.2f}")
k = true.argmax(); print("true best p", ps[k].round(3))

fig, ax = lm.figure("text", aspect=0.6)
ax.axvspan(lo, hi, color=lm.GOLD, alpha=0.15, lw=0)
ax.axhline(0, color="#999999", lw=0.6)
ax.plot(ps, L, color="#999999", lw=1.4, ls=(0, (4, 2)))
ax.plot(ps, Lc, color=lm.CORAL, lw=1.7)
ax.plot(ps, true, color=lm.ACCENT, lw=2.0)
ax.plot([p_old], [0], "o", color=lm.INK, ms=4.5, zorder=5)
lm.annotate(ax, "old policy", xy=(p_old - 0.005, 0.4), xytext=(0.36, 9.5))
ax.text(0.5, 25, "surrogate $L$:\nkeeps promising more", color="#888888", fontsize=7.5)
lm.annotate(ax, "true improvement\n$J(p) - J(p_{\\mathrm{old}})$", xy=(0.14, J(0.14) - J(p_old)),
            xytext=(0.03, 17), color=lm.ACCENT)
lm.annotate(ax, "clipped surrogate:\nflat, then penalising",
            xy=(0.8, Lc[np.abs(ps - 0.8).argmin()]), xytext=(0.5, -24), color=lm.CORAL)
ax.text((lo + hi) / 2, -27, "ratios\nwithin\n$1\\pm0.2$", fontsize=7, ha="center",
        color=lm.GOLD, va="bottom")
ax.set_xlim(0, 1); ax.set_ylim(-28, 32)
ax.set_xlabel("new policy's $P(\\mathrm{right})$")
ax.set_ylabel("improvement in $J$")
lm.save(fig, __file__, "ch06_surrogate")
