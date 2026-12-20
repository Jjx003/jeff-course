"""Chapter 1: a timeline of artificial neurons, 1943-2024.  Dates are those
given in the chapter text.  The shaded 'winter' bands are deliberately
approximate (historians draw their edges differently)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
# (year, label, level): level > 0 above the axis, < 0 below; |level| = height
EVENTS = [
    (1943, "McCulloch & Pitts:\nthe logical neuron", 3.0, "center"),
    (1949, "Hebb's\nlearning rule", -1.0, "center"),
    (1956, "Dartmouth\nworkshop", -2.0, "right"),
    (1958, "Rosenblatt's\nperceptron", 2.0, "center"),
    (1960, "ADALINE\n(Widrow & Hoff)", -2.0, "left"),
    (1969, "Minsky & Papert:\n$Perceptrons$", 3.0, "center"),
    (1970, "Linnainmaa: reverse-\nmode differentiation", -1.0, "center"),
    (1974, "Werbos's\nthesis", 1.0, "left"),
    (1982, "Hopfield\nnetworks", 2.0, "right"),
    (1986, "Rumelhart, Hinton\n& Williams: backprop", 3.0, "center"),
    (1989, "LeCun: zip codes;\nuniversal approx.", -2.0, "right"),
    (1997, "LSTM", -2.0, "center"),
    (1998, "LeNet-5\n& MNIST", 1.0, "center"),
    (2006, "deep belief\nnets", -1.0, "right"),
    (2009, "ImageNet\ndataset", -2.0, "center"),
    (2012, "AlexNet wins\nImageNet", 3.0, "center"),
    (2016, "AlphaGo", -1.0, "right"),
    (2017, "Transformer", -2.0, "left"),
    (2022, "ChatGPT", 3.0, "left"),
    (2024, "Nobel Prize:\nHopfield & Hinton", 2.0, "left"),
]
STAR = {1943, 1958, 1969, 1986, 1998, 2012}      # covered in detail in this chapter

fig, ax = plt.subplots(figsize=(lm.WIDTHS["wide"], 2.6))
for lo, hi, lab in [(1974, 1980, "first\nAI winter"), (1987, 1993, "second\nAI winter")]:
    ax.axvspan(lo, hi, ymin=0.0, ymax=1.0, color=lm.BLUE, alpha=0.07, lw=0)
    ax.text((lo + hi) / 2, 4.3, lab, ha="center", va="center", fontsize=7, color=lm.BLUE,
            style="italic")
ax.axhline(0, color=lm.INK, lw=1.0, zorder=2)
for yr in range(1940, 2030, 10):
    ax.plot([yr, yr], [-0.12, 0.12], color=lm.INK, lw=0.8, zorder=2)
    ax.text(yr, -0.32 if yr % 20 == 0 else -0.32, str(yr), ha="center", va="top",
            fontsize=7, color="#666666", zorder=4,
            bbox=dict(fc="white", ec="none", pad=0.6))
for yr, lab, lev, ha in EVENTS:
    col = lm.ACCENT if yr in STAR else lm.GRAY
    ax.plot([yr, yr], [0, lev], color=col, lw=0.8, zorder=1)
    ax.scatter([yr], [0], s=16 if yr in STAR else 10, color=col, zorder=3)
    va = "bottom" if lev > 0 else "top"
    dx = {"center": 0, "left": -0.5, "right": 0.5}[ha]
    if yr == 2016:
        dx = 0.8
    ax.text(yr + dx, lev + (0.06 if lev > 0 else -0.06), f"{lab}", ha=ha, va=va,
            fontsize=7.1, color=lm.INK if yr in STAR else "#555555", linespacing=1.05)
ax.set_xlim(1935, 2030); ax.set_ylim(-3.0, 4.9)
ax.axis("off")
lm.save(fig, __file__, "ch01_timeline")
