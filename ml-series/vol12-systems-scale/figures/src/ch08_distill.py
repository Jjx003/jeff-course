"""Chapter 8, Section 2: distillation on synthetic digits (see ch08_common).

A teacher MLP (196-600-300-10) is trained on 8,000 synthetic digit images.
  ch08_temperature.pdf  the teacher's softmax for one test image at T = 1, 4, 10.
  ch08_darkknowledge.pdf  Hinton et al.'s omitted-class experiment, redone:
      small students (196-64-10) are trained on the training set with every
      "3" removed, either on hard labels or on the teacher's soft targets at
      temperature T.  (a) per-class test accuracy, hard vs soft (T = 8);
      (b) accuracy on test 3s against T, raw and after shifting the class-3
      bias so that 10% of a separate unlabeled set is labelled "3".
Seeded; runs in well under a minute on one CPU core.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import ch08_common as c
import lmstyle as lm

lm.setup(accent="424949")
X, y = c.make_digits(8000, seed=1)
Xt, yt = c.make_digits(2000, seed=2)
Xu, _ = c.make_digits(1000, seed=3)          # unlabeled, for the bias shift
teacher = c.MLP([196, 600, 300, 10], seed=0).fit(X, c.one_hot(y, 10), epochs=15,
                                                   batch=128, lr=1e-3)
print("teacher test accuracy", teacher.accuracy(Xt, yt))
Zt = teacher.logits(X)

# ------------------------------------------------------------ temperature
Ztest = teacher.logits(Xt)
P1 = c.softmax(Ztest)
cand = np.where((yt == 7) & (P1.argmax(1) == 7) & (P1.max(1) > 0.97) & (P1.max(1) < 0.995))[0]
# pick the candidate whose runner-up classes carry the most structure at T=4
P4 = c.softmax(Ztest, 4)
i = cand[np.argmax([np.sort(P4[j])[-2] for j in cand])]
print("chosen test image", i, "p(T=1) =", np.round(P1[i], 4))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.75))
gs = fig.add_gridspec(1, 4, width_ratios=[0.62, 1, 1, 1], wspace=0.28)
ax0 = fig.add_subplot(gs[0])
ax0.imshow(Xt[i].reshape(c.S, c.S), cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
ax0.set_xticks([]); ax0.set_yticks([])
for s in ax0.spines.values():
    s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.6)
ax0.set_title("a test image", fontsize=8.5)
for k, T in enumerate([1, 4, 10]):
    ax = fig.add_subplot(gs[k + 1])
    p = c.softmax(Ztest[i:i + 1], T)[0]
    cols = [lm.ACCENT if d == 7 else lm.CORAL for d in range(10)]
    ax.bar(range(10), p, color=cols, width=0.72)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(10))
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.set_yticks([0, 0.5, 1] if k == 0 else [])
    if k > 0:
        ax.spines["left"].set_visible(False)
    ax.set_title(f"$T = {T}$", fontsize=9)
    top2 = np.argsort(p)[-2]
    ax.text(top2, p[top2] + 0.04, f"{p[top2]:.2f}" if p[top2] >= 0.01 else f"{p[top2]:.4f}",
            ha="center", fontsize=7, color=lm.CORAL)
    ax.text(7, p[7] + 0.04, f"{p[7]:.2f}", ha="center", fontsize=7, color=lm.ACCENT)
fig.text(0.62, -0.06, "class", ha="center", fontsize=8.5)
lm.save(fig, __file__, "ch08_temperature")

# ------------------------------------------------------------ omitted class
keep = y != 3
EP = 40


def student(T=None):
    s = c.MLP([196, 64, 10], seed=1)
    if T is None:
        return s.fit(X[keep], c.one_hot(y[keep], 10), epochs=EP, batch=128, lr=2e-3)
    return s.fit(X[keep], c.softmax(Zt[keep], T), epochs=EP, batch=128, lr=2e-3, T=T)


def shifted_pred(s):
    Zu = s.logits(Xu)
    for d in np.linspace(0, 12, 481):
        if np.mean((Zu + d * (np.arange(10) == 3)).argmax(1) == 3) >= 0.10:
            break
    Z = s.logits(Xt)
    Z[:, 3] += d
    return Z.argmax(1), d


hard = student()
ph = hard.logits(Xt).argmax(1)
Ts = [1, 2, 4, 8, 16, 32]
raw3, adj3, raw_all = [], [], []
soft8 = None
for T in Ts:
    s = student(T)
    p = s.logits(Xt).argmax(1)
    pa, d = shifted_pred(s)
    raw3.append(np.mean(p[yt == 3] == 3)); adj3.append(np.mean(pa[yt == 3] == 3))
    raw_all.append(np.mean(p == yt))
    print(f"T={T}: overall {raw_all[-1]:.3f}, 3s raw {raw3[-1]:.3f}, shifted {adj3[-1]:.3f} (shift {d:.2f})")
    if T == 8:
        soft8, soft8_adj = p, pa
print("hard: overall", np.mean(ph == yt), "3s", np.mean(ph[yt == 3] == 3))
phs, dh = shifted_pred(hard)
print("hard with shift: 3s", np.mean(phs[yt == 3] == 3), "shift", dh)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3),
                             gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.3))
acc_h = [np.mean(ph[yt == k] == k) for k in range(10)]
acc_s = [np.mean(soft8[yt == k] == k) for k in range(10)]
xs = np.arange(10)
a1.bar(xs - 0.19, acc_h, 0.36, color=lm.GRAY, label="hard labels")
a1.bar(xs + 0.19, acc_s, 0.36, color=lm.ACCENT, label="soft targets, $T=8$")
a1.axvspan(2.5, 3.5, color=lm.GOLD, alpha=0.15, lw=0)
a1.set_xticks(xs); a1.tick_params(axis="x", length=0)
a1.set_ylim(0, 1.32); a1.set_yticks([0, 0.5, 1])
a1.set_ylabel("test accuracy")
a1.set_xlabel("digit class")
a1.set_title("(a) students that never saw a 3", fontsize=9)
a1.text(3, acc_s[3] + 0.04, f"{acc_s[3]:.0%}", ha="center", fontsize=7.5, color=lm.ACCENT)
a1.text(2.82, 0.04, "0%", ha="center", fontsize=7.5, color="#555555")
a1.legend(loc="upper center", ncol=2, fontsize=7.3, handlelength=1, bbox_to_anchor=(0.5, 1.02))

a2.plot(Ts, raw3, "o-", color=lm.ACCENT, ms=3.5)
a2.plot(Ts, adj3, "o--", color=lm.CORAL, ms=3.5)
a2.axhline(0, color=lm.GRAY, lw=1.2)
a2.set_xscale("log", base=2)
a2.set_xticks(Ts); a2.set_xticklabels([str(t) for t in Ts])
a2.set_ylim(-0.04, 1.0); a2.set_yticks([0, 0.5, 1])
a2.set_xlabel("temperature $T$")
a2.set_ylabel("accuracy on test 3s")
a2.set_title("(b) the hotter, the more it learns", fontsize=9)
a2.text(1.07, 0.42, "with a class-3\nbias shift", color=lm.CORAL, fontsize=7.5)
a2.text(8.5, raw3[3] - 0.17, "raw", color=lm.ACCENT, fontsize=7.5)
a2.text(9, 0.035, "hard labels", color="#555555", fontsize=7.5)
lm.save(fig, __file__, "ch08_darkknowledge")

print("bars (a): hard", np.round(acc_h, 3), "soft", np.round(acc_s, 3))
print("adjusted T=8 overall", np.mean(soft8_adj == yt))
for T in [1, 4, 10]:
    print("T", T, np.round(c.softmax(Ztest[i:i + 1], T)[0], 4))
