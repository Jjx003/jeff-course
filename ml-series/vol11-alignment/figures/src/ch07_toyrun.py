"""Ch 7: a toy GRPO run in which an outcome reward teaches a policy to think longer.

Toy environment (all numbers invented for illustration):
  * three difficulty levels needing m = 2, 5, 9 reasoning steps;
  * each "thinking" token completes one step with probability 0.7;
  * if all steps are complete when the policy stops, the answer is right
    with probability 0.95 (a 5% slip rate); otherwise it guesses and is right
    with probability 0.15;
  * hitting the 24-token limit without stopping is truncated: reward 0.
Policy: at thinking position t, for difficulty d, stop with probability
sigmoid(theta[d, t]); initial stop probability 0.25 per token (mean length 3).
Training: GRPO with G = 8 samples per prompt, 32 prompts per step, rewards
0/1, advantages (r - mean)/std, per-response 1/|o| token averaging, k3 KL
penalty to the initial policy with beta = 0.02, one Adam step per batch
(on-policy, so the PPO clip never binds). Curves are exact expectations
under the current policy, recorded every step.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import binom
import lmstyle as lm

lm.setup(accent="2E86C1")
LMAX, M, S, GUESS, SLIP = 24, np.array([2, 5, 9]), 0.7, 0.15, 0.05


def q(d, L):
    L = np.asarray(L)
    F = 1 - binom.cdf(M[d] - 1, L, S)
    return np.where(L >= LMAX, 0.0, GUESS + (1 - GUESS - SLIP) * F)


def lengthdist(th):
    st = 1 / (1 + np.exp(-th))
    P = np.zeros(LMAX + 1); surv = 1.0
    for t in range(LMAX):
        P[t] = surv * st[t]; surv *= 1 - st[t]
    P[LMAX] = surv
    return P


def run(steps=400, B=32, G=8, beta=0.02, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    th = np.full((3, LMAX), np.log(0.25 / 0.75)); ref = th.copy()
    m = np.zeros_like(th); v = np.zeros_like(th)
    Ls = np.arange(LMAX + 1)
    acc, mlen = [], []
    for it in range(steps + 1):
        P = [lengthdist(th[d]) for d in range(3)]
        acc.append([(P[d] * q(d, Ls)).sum() for d in range(3)])
        mlen.append([(P[d] * Ls).sum() for d in range(3)])
        if it == steps:
            break
        grad = np.zeros_like(th)
        for d in rng.integers(0, 3, B):
            st = 1 / (1 + np.exp(-th[d])); sr = 1 / (1 + np.exp(-ref[d]))
            stop = rng.random((G, LMAX)) < st
            L = np.where(stop.any(1), stop.argmax(1), LMAX)
            r = (rng.random(G) < q(d, L)).astype(float)
            A = (r - r.mean()) / (r.std() + 1e-6)
            for i in range(G):
                n = min(L[i] + 1, LMAX)              # actions taken
                think = np.arange(min(L[i], LMAX))
                g = np.zeros(LMAX); kg = np.zeros(LMAX)
                g[think] = -st[think]                # d log(1 - s) / d theta
                ell = np.log(1 - st[think]) - np.log(1 - sr[think])
                kg[think] = (1 - np.exp(-ell)) * (-st[think])   # gradient of k3
                if L[i] < LMAX:
                    t = L[i]; g[t] = 1 - st[t]       # d log s / d theta
                    ell = np.log(st[t]) - np.log(sr[t])
                    kg[t] = (1 - np.exp(-ell)) * (1 - st[t])
                grad[d] += (A[i] * g - beta * kg) / n / G
        grad /= B
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        th += lr * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8)
    return np.array(acc), np.array(mlen)


acc, mlen = run()
print("start acc", acc[0].round(3), "end acc", acc[-1].round(3))
print("start len", mlen[0].round(2), "end len", mlen[-1].round(2))
cols = [lm.GREEN, lm.ACCENT, lm.PURPLE]
names = ["easy (2 steps)", "medium (5)", "hard (9)"]
fig, (a1, a2, a3) = lm.figure("wide", aspect=0.33, ncols=3,
                              gridspec_kw=dict(wspace=0.36))
it = np.arange(len(acc))
for d in range(3):
    a1.plot(it, acc[:, d], color=cols[d], lw=1.7)
    a2.plot(it, mlen[:, d], color=cols[d], lw=1.7)
a1.text(405, acc[-1, 0] + 0.045, "easy", color=cols[0], fontsize=7.3, ha="right")
a1.text(150, 0.62, "medium", color=cols[1], fontsize=7.3)
a1.text(110, 0.42, "hard", color=cols[2], fontsize=7.3)
a1.set_ylim(0, 1); a1.set_xlim(0, 400)
a1.set_xlabel("GRPO step"); a1.set_ylabel("accuracy")
a1.set_title("(a) accuracy", loc="left", fontsize=8.5)
for d in range(3):
    a2.text(405, mlen[-1, d] + (0.7 if d else -2.0), names[d], color=cols[d], fontsize=7.3, ha="right")
a2.set_xlim(0, 400); a2.set_ylim(0, 22)
a2.set_xlabel("GRPO step"); a2.set_ylabel("mean thinking tokens")
a2.set_title("(b) thinking length", loc="left", fontsize=8.5)
L = np.arange(0, LMAX)
for d in range(3):
    a3.plot(L, q(d, L), color=cols[d], lw=1.6, marker="o", ms=2.2)
    Lbar = mlen[-1, d]
    a3.plot([Lbar], [np.interp(Lbar, L, q(d, L))], "D", ms=5.5, color=cols[d],
            mec="white", mew=0.8, zorder=5)
a3.plot([LMAX - 1, LMAX], [q(2, LMAX - 1), 0], color="#999999", lw=0.8, ls=":")
a3.axvline(LMAX, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
a3.text(LMAX - 0.4, 0.42, "length\nlimit", color=lm.CORAL, fontsize=7, ha="right")
a3.axhline(GUESS, color="#999999", lw=0.6, ls=":")
a3.text(23, GUESS - 0.07, "guessing", fontsize=7.2, color="#888888", ha="right")
a3.set_xlim(0, LMAX + 0.5); a3.set_ylim(0, 1)
a3.set_xlabel("thinking tokens $L$"); a3.set_ylabel("P(correct $\\mid L$)")
a3.set_title("(c) what thinking buys", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_toyrun")
