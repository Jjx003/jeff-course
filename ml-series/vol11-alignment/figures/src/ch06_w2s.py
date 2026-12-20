"""Ch 6: weak-to-strong generalisation in a toy linear world.

Inputs x ~ N(0, I_20). The truth is y = sign(u . x) with u = e1. A weak
supervisor labels with y_w = sign(v . x), where v is 60 degrees from u
(accuracy 1 - 60/180 = 2/3). A student is logistic regression on features
z = S x, trained by full-batch gradient descent (lr 0.02, from a small
random start) on 1,000 weakly labelled examples. S = diag(s, 1, ..., 1):
s = 3 makes the true direction "salient" (a student whose pretraining has
already made the concept easy to express); s = 1 is a student with no such
head start. Accuracy of a linear rule w in x-space is 1 - angle(w, u) / pi.
(a) The geometry: u, v and the direction S^2 v that the student's first
gradient steps follow. (b) Test accuracy vs training steps for each student,
the weak supervisor, and the same salient student trained on true labels.
Seeded.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(1)
D, N, c = 20, 1000, 0.5
u = np.zeros(D); u[0] = 1
v = np.zeros(D); v[0] = c; v[1] = np.sqrt(1 - c ** 2)
X = rng.standard_normal((N, D))
yt, yw = np.sign(X @ u), np.sign(X @ v)
acc = lambda w: 1 - np.arccos(np.clip(w @ u / np.linalg.norm(w), -1, 1)) / np.pi
w0 = rng.standard_normal(D) * 0.05
STEPS = 50000
ck = np.unique(np.round(np.logspace(0, np.log10(STEPS), 120)).astype(int))


def train(s, y):
    S = np.ones(D); S[0] = s
    Z = X * S
    w = w0.copy(); out = []
    j = 0
    for t in range(1, STEPS + 1):
        w -= 0.02 * (Z.T @ (sig(Z @ w) - (y + 1) / 2)) / N
        if t == ck[j]:
            out.append(acc(S * w)); j += 1
    return np.array(out)


sal = train(3.0, yw)
flat = train(1.0, yw)
ceil = train(3.0, yt)
weak = acc(v)
i = sal.argmax()
pgr = (sal[i] - weak) / (ceil[-1] - weak)
print(f"weak {weak:.3f}  peak {sal[i]:.3f} at step {ck[i]}  final {sal[-1]:.3f}  "
      f"ceiling {ceil[-1]:.3f}  flat final {flat[-1]:.3f}  PGR at peak {pgr:.2f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.38, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.0, 1.3], wspace=0.32))
# (a) geometry
th = np.linspace(0, 2 * np.pi, 200)
a1.fill(1.35 * np.cos(th), 0.45 * np.sin(th), color=lm.ACCENT, alpha=0.08, lw=0)
a1.plot(1.35 * np.cos(th), 0.45 * np.sin(th), color=lm.ACCENT, lw=0.6, alpha=0.6)
a1.text(0.1, -0.6, "the student's representation\nis stretched along the truth",
        fontsize=7, color=lm.ACCENT, ha="center", va="top")
def arrow(vec, col):
    a1.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0))
arrow((1.05, 0), lm.GREEN)
a1.text(1.0, -0.2, "truth $\\mathbf{u}$", color=lm.GREEN, fontsize=7.5, ha="right")
vv = np.array([0.5, np.sqrt(0.75)]) * 1.05
arrow(tuple(vv), lm.CORAL)
a1.text(vv[0] + 0.07, vv[1] - 0.02, "weak teacher $\\mathbf{v}$\n(60° off)", color=lm.CORAL, fontsize=7.5)
sv = np.array([9 * c, np.sqrt(1 - c ** 2)]); sv = sv / np.linalg.norm(sv) * 1.05
ang = np.degrees(np.arctan2(sv[1], sv[0]))
arrow(tuple(sv), lm.ACCENT)
a1.text(sv[0] + 0.08, sv[1] - 0.2, "student's first\nsteps, $\\mathbf{S}^2\\mathbf{v}$\n(%.0f° off)" % ang,
        color=lm.ACCENT, fontsize=7.5)
a1.set_xlim(-1.4, 2.1); a1.set_ylim(-1.05, 1.3)
a1.set_aspect("equal")
a1.axis("off")
a1.set_title("(a) the geometry", loc="left", fontsize=8.5)

# (b) curves
a2.semilogx(ck, ceil, color=lm.GREEN, lw=1.6)
a2.semilogx(ck, sal, color=lm.ACCENT, lw=1.9)
a2.semilogx(ck, flat, color=lm.GRAY, lw=1.6)
a2.axhline(weak, color=lm.CORAL, lw=1.0, ls=(0, (3, 2)))
a2.text(1.2, ceil[-1] + 0.012, "strong student on true labels (ceiling)", color=lm.GREEN,
        fontsize=7.5)
a2.text(STEPS * 1.25, weak, "weak\nteacher", color=lm.CORAL, fontsize=7.5, va="center", clip_on=False)
a2.text(1.6e2, 0.455, "student with no head start,\non weak labels", color="#666B73", fontsize=7.5)
a2.annotate("", xy=(ck[i], sal[i]), xytext=(ck[i], weak),
            arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7, shrinkA=0, shrinkB=0))
lm.annotate(a2, "teacher-to-ceiling gap\nrecovered at best: %.0f%%" % (100 * pgr),
            xy=(ck[i] * 1.05, (sal[i] + weak) / 2), xytext=(1.2e3, 0.745))
lm.annotate(a2, "salient student on weak labels:\nbeats its teacher, then\nslowly learns its mistakes",
            xy=(ck[60], sal[60]), xytext=(1.5e2, 0.855), color=lm.ACCENT)
a2.set_ylim(0.4, 1.03)
a2.set_xlim(1, STEPS)
a2.set_xlabel("gradient steps")
a2.set_ylabel("test accuracy (vs. truth)")
a2.set_title("(b) training on the weak teacher's labels", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_w2s")
