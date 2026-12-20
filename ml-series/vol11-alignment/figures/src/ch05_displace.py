"""Ch 5: likelihood displacement -- the chosen response can lose probability.

A toy log-linear policy over six responses to one prompt. Each response has
two features: phi_1 = 'answers the question', phi_2 = 'politeness'.
Policy: log pi_theta(y) = log pi_ref(y) + theta . phi(y) - log-normaliser,
theta in R^2 starting at 0. One preference pair: chosen = a polite answer,
rejected = the same answer said curtly. DPO (beta = 0.1) by gradient descent
on this single pair. Because grad log pi(y_w) - grad log pi(y_l)
= phi(y_w) - phi(y_l), theta only ever moves along that difference -- the
'politeness' axis -- and the response with the most politeness (an effusive
reply that never answers) eventually takes over. All numbers synthetic.
(a) the responses in feature space; (b) probabilities during training;
(c) the implicit-reward margin keeps rising throughout.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
names = ["chosen: polite answer", "rejected: curt answer", "plain answer",
         "partial answer", "off-topic", "effusive, no answer"]
phi = np.array([[1.0, 0.6], [1.0, -0.2], [1.0, 0.1], [0.5, 0.3], [0.0, 0.0], [0.0, 1.5]])
ref = np.array([0.25, 0.25, 0.30, 0.08, 0.10, 0.02])
cols = [lm.GREEN, lm.CORAL, lm.GRAY, lm.PURPLE, "#B0B4BA", lm.GOLD]
beta, eta, T = 0.1, 0.02, 600
lref = np.log(ref)
sig = lambda t: 1 / (1 + np.exp(-t))


def logpi(th):
    l = lref + phi @ th
    return l - np.log(np.exp(l - l.max()).sum()) - l.max()


th = np.zeros(2)
P, M, TH = [], [], []
for t in range(T + 1):
    lp = logpi(th)
    m = beta * ((lp[0] - lref[0]) - (lp[1] - lref[1]))
    P.append(np.exp(lp)); M.append(m); TH.append(th.copy())
    # d loss / d theta = -beta (1 - sig(m)) (phi_w - phi_l)
    th = th + eta * (1 - sig(m)) * (phi[0] - phi[1])   # eta absorbs beta
P, M, TH = np.array(P), np.array(M), np.array(TH)
print("final theta", TH[-1], "final probs", P[-1].round(3), "margin", M[-1].round(2))
kpk = P[:, 0].argmax()
print("chosen peaks at step", kpk, "p=", P[kpk, 0].round(3), "-> final", P[-1, 0].round(3))
assert P[-1, 0] < P[0, 0] and P[-1, 1] < P[0, 1] and np.all(np.diff(M) > 0)

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 0.8], wspace=0.42)
a = fig.add_subplot(gs[0, 0])
for k in range(6):
    a.scatter(*phi[k], s=900 * ref[k] + 12, color=cols[k], alpha=0.9, lw=0, zorder=3)
off = {0: (-0.15, 0.0, "right"), 1: (-0.15, -0.02, "right"), 2: (-0.17, 0.0, "right"),
       3: (0.0, 0.14, "center"), 4: (0.07, -0.13, "left"), 5: (0.08, 0.0, "left")}
short = ["chosen", "rejected", "plain", "partial", "off-topic", "effusive,\nno answer"]
for k in range(6):
    dx, dy, ha = off[k]
    a.text(phi[k, 0] + dx, phi[k, 1] + dy, short[k], fontsize=7, color=cols[k] if k != 4 else "#777777",
           ha=ha, va="center")
a.annotate("", xy=(1.32, 0.6), xytext=(1.32, -0.2),
           arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.3))
a.text(1.36, 0.2, r"$\phi_w\!-\!\phi_l$", color=lm.ACCENT, fontsize=8, ha="left", rotation=90, va="center")
for lev in [0.0, 0.5, 1.0, 1.5]:
    a.axhline(lev, color=lm.ACCENT, lw=0.4, alpha=0.25, zorder=0)
a.set_xlim(-0.3, 1.5); a.set_ylim(-0.5, 1.8)
a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1, 1.5])
a.set_xlabel(r"$\phi_1$: answers the question")
a.set_ylabel(r"$\phi_2$: politeness")
a.set_title("(a) six responses", loc="left", fontsize=8.5)

b = fig.add_subplot(gs[0, 1])
steps = np.arange(T + 1)
for k in [5, 0, 1, 2, 3, 4]:
    b.plot(steps, P[:, k], color=cols[k], lw=1.6 if k in (0, 1, 5) else 1.0)
b.set_xlim(0, T); b.set_ylim(0, 1.0)
b.text(T * 0.97, P[-1, 5] - 0.06, "effusive, no answer", color=lm.WARN, fontsize=7.3, ha="right", va="top")
b.text(kpk + 60, P[kpk, 0] + 0.03, "chosen", color=lm.GREEN, fontsize=7.3, va="bottom")
b.text(18, P[18, 1] - 0.03, "rejected", color=lm.CORAL, fontsize=7.3, va="top")
b.text(T * 0.55, P[int(T * 0.55), 2] + 0.03, "plain", color="#666666", fontsize=7, va="bottom")
b.plot([kpk], [P[kpk, 0]], "o", ms=3, color=lm.GREEN)
b.set_xlabel("DPO step"); b.set_ylabel(r"$\pi_\theta(y\mid x)$")
b.set_title("(b) where the probability goes", loc="left", fontsize=8.5)

c = fig.add_subplot(gs[0, 2])
c.plot(steps, M / beta, color=lm.ACCENT, lw=1.6)
c.set_xlim(0, T)
c.set_xlabel("DPO step")
c.set_ylabel(r"margin $h$ (nats)")
c.set_title("(c) the loss is happy", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_displace")
