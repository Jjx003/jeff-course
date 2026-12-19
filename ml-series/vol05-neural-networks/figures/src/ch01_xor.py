"""Chapter 1: XOR defeats a single perceptron.
(a) three attempted lines, each gets at least one corner wrong.
(b) mistakes per pass through the data for the perceptron rule (eta=1, w=0
start, corners visited in a fixed order): AND and OR reach zero, XOR never does
(its weights return to zero after every pass)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
C = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
Cb = np.c_[np.ones(4), C]
TARGETS = {"AND": [-1, -1, -1, 1], "OR": [-1, 1, 1, 1], "XOR": [-1, 1, 1, -1]}


def run(t, epochs=14):
    t = np.array(t, float); w = np.zeros(3); hist = []
    for _ in range(epochs):
        m = 0
        for x, yy in zip(Cb, t):
            if yy * (w @ x) <= 0:
                w += yy * x; m += 1
        hist.append(m)
    return hist, w


fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3),
                             gridspec_kw=dict(width_ratios=[1, 1.35]))
LIM = (-0.4, 1.4)
lines = [((1, 1, -0.5), lm.GREEN, "1 wrong"),      # OR-like: gets (1,1) wrong
         ((1, -1, -0.5), lm.PURPLE, "1 wrong"),    # gets (0,1) wrong
         ((1, 0, -0.5), lm.GOLD, "2 wrong")]       # vertical line
g = np.linspace(*LIM, 50)
for (w1, w2, b), col, lab in lines:
    if w2 != 0:
        a1.plot(g, -(b + w1 * g) / w2, color=col, lw=1.2)
    else:
        a1.axvline(-b / w1, color=col, lw=1.2)
xorlab = [0, 1, 1, 0]
for (x, y), f in zip(C, xorlab):
    if f:
        a1.scatter([x], [y], s=60, color=lm.ACCENT, edgecolor="white", zorder=5)
    else:
        a1.scatter([x], [y], s=50, marker="s", facecolor="white", edgecolor=lm.CORAL, lw=1.4, zorder=5)
a1.text(1.38, -0.32, "1 wrong", color=lm.GREEN, fontsize=7.5, ha="right")
a1.text(1.40, 0.36, "1 wrong", color=lm.PURPLE, fontsize=7.5, ha="right", va="top")
a1.text(0.53, 1.30, "2 wrong", color=lm.WARN, fontsize=7.5, ha="left")
a1.set_xlim(*LIM); a1.set_ylim(*LIM); a1.set_aspect("equal")
a1.set_xticks([0, 1]); a1.set_yticks([0, 1])
a1.set_xlabel("$x_1$", labelpad=1); a1.set_ylabel("$x_2$", rotation=0, labelpad=2)
a1.set_title("(a) every line fails", loc="left", fontsize=9)

ep = np.arange(1, 15)
cols = {"AND": lm.GREEN, "OR": lm.PURPLE, "XOR": lm.CORAL}
for name, t in TARGETS.items():
    h, w = run(t)
    print(name, h, w)
    a2.plot(ep, h, marker="o", ms=3.5, color=cols[name], lw=1.4)
a2.text(14.3, 4.0, "XOR", color=lm.CORAL, fontsize=8.5, va="center")
a2.text(9.4, 0.18, "AND", color=lm.GREEN, fontsize=8.5, va="bottom")
a2.text(6.4, 0.18, "OR", color=lm.PURPLE, fontsize=8.5, va="bottom")
a2.set_xlim(0.5, 15.8); a2.set_ylim(-0.3, 4.6)
a2.set_yticks([0, 1, 2, 3, 4])
a2.set_xlabel("pass through the four corners (epoch)")
a2.set_ylabel("mistakes in that pass")
a2.set_title("(b) the perceptron rule on each gate", loc="left", fontsize=9)
fig.subplots_adjust(wspace=0.38)
lm.save(fig, __file__, "ch01_xor")
