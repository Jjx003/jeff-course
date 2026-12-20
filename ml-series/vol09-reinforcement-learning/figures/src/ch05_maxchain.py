"""Ch05: overestimation travels backwards (the maximisation-bias example of
Sutton & Barto, Example 6.7, re-simulated here).

From A: 'right' ends the episode with reward 0; 'left' goes to B with reward 0.
From B: any of 10 actions ends the episode with reward ~ N(-0.1, 1).
So 'left' is worth -0.1 and 'right' is worth 0. Tabular Q-learning vs double
Q-learning, alpha = 0.1, epsilon = 0.1, gamma = 1, Q initialised to 0,
ties broken at random; 10,000 independent runs (seeded), vectorised.
(a) fraction of runs choosing 'left' in A, per episode;
(b) the estimate of Q(A, left) (double: average of the two tables).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

R, E, NB, alpha, eps = 10_000, 300, 10, 0.1, 0.1
rng = np.random.default_rng(1)
ar = np.arange(R)

def argmax_rand(Q):
    """Row-wise argmax with random tie-breaking."""
    return (Q + 1e-9 * rng.random(Q.shape) * (Q == Q.max(1, keepdims=True))).argmax(1)

def eps_greedy(Q):
    g = argmax_rand(Q)
    r = rng.random(len(Q)) < eps
    return np.where(r, rng.integers(Q.shape[1], size=len(Q)), g)

def run(double):
    QA = [np.zeros((R, 2)), np.zeros((R, 2))]        # A: 0 = left, 1 = right
    QB = [np.zeros((R, NB)), np.zeros((R, NB))]
    left_frac, qal = [], []
    for ep in range(E):
        a = eps_greedy(QA[0] + QA[1] if double else QA[0])
        left = a == 0
        left_frac.append(left.mean())
        b = eps_greedy(QB[0] + QB[1] if double else QB[0])
        rb = rng.normal(-0.1, 1.0, R)
        if not double:
            Q, Qb = QA[0], QB[0]
            # A -> B (left): target 0 + max_b Q(B, b); A -> end (right): target 0
            tgt = np.where(left, Qb.max(1), 0.0)
            Q[ar, a] += alpha * (tgt - Q[ar, a])
            # B -> end, only for runs that went left
            upd = alpha * (rb - Qb[ar, b]) * left
            Qb[ar, b] += upd
            qal.append(Q[:, 0].mean())
        else:
            which = rng.random(R) < 0.5                 # update table 0 or 1
            for i in (0, 1):
                m = which if i == 0 else ~which
                Qi, Qj, Qbi, Qbj = QA[i], QA[1 - i], QB[i], QB[1 - i]
                bstar = argmax_rand(Qbi)
                tgt = np.where(left, Qbj[ar, bstar], 0.0)
                Qi[ar, a] += alpha * (tgt - Qi[ar, a]) * m
                Qbi[ar, b] += alpha * (rb - Qbi[ar, b]) * left * m
            qal.append(0.5 * (QA[0][:, 0] + QA[1][:, 0]).mean())
    return np.array(left_frac), np.array(qal)

ql, qq = run(False)
dl, dq = run(True)
print("Q-learning: peak left %.2f at ep %d; left in eps 250-300 %.3f; peak Q(A,left) %.3f"
      % (ql.max(), ql.argmax() + 1, ql[250:].mean(), qq.max()))
print("Double Q  : peak left %.2f; left in eps 250-300 %.3f; peak Q(A,left) %.3f"
      % (dl.max(), dl[250:].mean(), dq.max()))

ep = np.arange(1, E + 1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4))
fig.subplots_adjust(wspace=0.3)
a1.plot(ep, 100 * ql, color=lm.CORAL, lw=1.6)
a1.plot(ep, 100 * dl, color=lm.ACCENT, lw=1.6)
a1.axhline(5, color=lm.GRAY, ls=(0, (3, 2)), lw=0.9)
lm.annotate(a1, "best possible with\n$\\varepsilon = 0.1$: 5%", xy=(240, 5.3), xytext=(228, 50), ha="center",
            color="#666666")
a1.text(62, 84, "Q-learning", color=lm.CORAL, fontsize=8)
a1.text(68, 17, "double\nQ-learning", color=lm.ACCENT, fontsize=8, va="bottom")
a1.set_xlim(1, E); a1.set_ylim(0, 100)
a1.set_xlabel("episode"); a1.set_ylabel("% of runs choosing left in A")
a1.set_title("(a) lured towards the noisy side", fontsize=8.5)

a2.axhline(-0.1, color=lm.GRAY, ls=(0, (3, 2)), lw=0.9)
a2.axhline(0, color="#999999", lw=0.6)
a2.plot(ep, qq, color=lm.CORAL, lw=1.6)
a2.plot(ep, dq, color=lm.ACCENT, lw=1.6)
a2.text(298, -0.115, "true value $-0.1$", color=lm.GRAY, fontsize=7.2, ha="right", va="top")
a2.text(60, qq[60] + 0.02, "Q-learning", color=lm.CORAL, fontsize=8, va="bottom")
a2.text(30, -0.04, "double Q-learning", color=lm.ACCENT, fontsize=8, va="top")
a2.set_xlim(1, E); a2.set_ylim(-0.135, 0.125)
a2.set_xlabel("episode"); a2.set_ylabel("average estimate of $Q(A,\\mathrm{left})$")
a2.set_title("(b) the optimism has leaked back to A", fontsize=8.5)
lm.save(fig, __file__, "ch05_maxchain")
