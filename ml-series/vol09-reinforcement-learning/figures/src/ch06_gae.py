"""Ch06: generalised advantage estimation trades bias for variance.

(a) The weight lambda^l that GAE puts on the TD error l steps ahead (gamma = 1).
(b) A chain of 11 cells (9 non-terminal), start in the middle, terminal at both
    ends; +10 for reaching the right end, plus N(0, 1) noise on every reward;
    each action moves the intended way with prob. 0.9, the other way with 0.1.
    Policy: P(right) = 0.5 in every cell, a tabular softmax with one logit per
    cell. The critic V is the true v_pi plus fixed errors (sd 1.5, seeded).
    For each lambda we estimate the policy gradient from 20,000 seeded episodes,
    g_hat = sum_t A_hat_t^lambda * dlogpi(a_t|s_t)/dtheta, and compare with the
    exact gradient eta(s) p(1-p) (q(s,right) - q(s,left)). We plot squared bias
    and variance/B for a batch of B = 16 episodes.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

N, slip, sig, B = 11, 0.1, 1.0, 16
idx = list(range(1, N - 1)); start = N // 2
pR = np.full(N, 0.5)
Rend = lambda s2: 10.0 if s2 == N - 1 else 0.0
P = np.zeros((N, N)); r = np.zeros(N)
for s in idx:
    for a, pa in ((1, pR[s]), (0, 1 - pR[s])):
        d = 1 if a else -1
        for s2, qq in ((s + d, 1 - slip), (s - d, slip)):
            P[s, s2] += pa * qq; r[s] += pa * qq * Rend(s2)
Pi = P[np.ix_(idx, idx)]
v = np.zeros(N); v[idx] = np.linalg.solve(np.eye(N - 2) - Pi, r[idx])
q = np.zeros((N, 2))
for s in idx:
    for a in (0, 1):
        d = 1 if a else -1
        q[s, a] = sum(pr * (Rend(s2) + v[s2]) for s2, pr in ((s + d, 1 - slip), (s - d, slip)))
e = np.zeros(N - 2); e[idx.index(start)] = 1
eta = np.zeros(N); eta[idx] = np.linalg.solve(np.eye(N - 2) - Pi.T, e)   # expected visits
g_true = eta * pR * (1 - pR) * (q[:, 1] - q[:, 0])
V = v.copy(); V[idx] = v[idx] + np.random.default_rng(3).normal(0, 1.5, len(idx))

rng = np.random.default_rng(0)
lams = np.concatenate([np.linspace(0, 0.9, 19), np.linspace(0.925, 1, 4)]); M = 20_000
G = np.zeros((len(lams), M, N))
for m in range(M):
    s, S, A, Rw, S2 = start, [], [], [], []
    while 0 < s < N - 1:
        a = int(rng.random() < pR[s]); d = 1 if a else -1
        s2 = s + d if rng.random() < 1 - slip else s - d
        S.append(s); A.append(a); Rw.append(Rend(s2) + sig * rng.normal()); S2.append(s2); s = s2
    S, A, Rw, S2 = map(np.array, (S, A, Rw, S2))
    Vn = np.where((S2 == 0) | (S2 == N - 1), 0.0, V[S2])
    delta = Rw + Vn - V[S]
    psi = A - pR[S]
    T = len(S)
    for li, lam in enumerate(lams):
        acc, adv = 0.0, np.zeros(T)
        for t in range(T - 1, -1, -1):
            acc = delta[t] + lam * acc; adv[t] = acc
        np.add.at(G[li, m], S, adv * psi)
bias2 = np.array([np.sum((G[li].mean(0) - g_true) ** 2) for li in range(len(lams))])
var = np.array([np.sum(G[li].var(0)) for li in range(len(lams))]) / B
mse = bias2 + var
for li in (0, 10, 14, 18, len(lams) - 1):
    print(f"lambda={lams[li]:.2f}: bias^2={bias2[li]:.3f}  var/B={var[li]:.3f}  total={mse[li]:.3f}")
print("best lambda", lams[mse.argmin()])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(width_ratios=[1, 1.25]))
fig.subplots_adjust(wspace=0.3)
ls_ = np.arange(0, 12)
cols = [lm.CORAL, lm.GOLD, lm.ACCENT, lm.PURPLE]
for lam, c in zip((0.0, 0.5, 0.9, 1.0), cols):
    w = lam ** ls_ if lam > 0 else (ls_ == 0).astype(float)
    a1.plot(ls_, w, "-o", color=c, ms=3.2, lw=1.3)
lm.annotate(a1, "$\\lambda=0$: only $\\delta_t$", xy=(0.5, 0.5), xytext=(5.0, 0.17), color=lm.CORAL)
a1.text(11, 1.05, "$\\lambda = 1$: all equally (Monte Carlo)", color=lm.PURPLE, fontsize=7.5, ha="right")
a1.text(9.2, 0.47, "$\\lambda=0.9$", color=lm.ACCENT, fontsize=7.5)
a1.text(2.1, 0.3, "$\\lambda=0.5$", color=lm.GOLD, fontsize=7.5)
a1.set_xticks(range(0, 12, 2))
a1.set_ylim(0, 1.15); a1.set_xlim(-0.6, 11.6)
a1.set_xlabel("steps ahead, $l$"); a1.set_ylabel("weight on $\\delta_{t+l}$")
a1.set_title("(a) how far ahead GAE looks", fontsize=8.5, loc="left")

a2.plot(lams, bias2, color=lm.CORAL, lw=1.6)
a2.plot(lams, var, color=lm.BLUE, lw=1.6)
a2.plot(lams, mse, color=lm.INK, lw=1.9)
k = mse.argmin()
a2.plot([lams[k]], [mse[k]], "o", color=lm.INK, ms=4.5)
a2.text(0.02, 5.6, "bias$^2$", color=lm.CORAL, fontsize=8)
a2.text(0.03, var[0] - 2.4, "variance", color=lm.BLUE, fontsize=8)
a2.text(0.5, mse[10] + 1.0, "total error", color=lm.INK, fontsize=8)
lm.annotate(a2, f"best $\\lambda \\approx {lams[k]:.2f}$", xy=(lams[k], mse[k]),
            xytext=(0.42, 14.0))
a2.set_xlim(0, 1); a2.set_ylim(0, max(mse.max(), 20) * 1.05)
a2.set_xlabel("$\\lambda$"); a2.set_ylabel("squared error of gradient")
a2.set_title("(b) bias and variance of the gradient estimate", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_gae")
