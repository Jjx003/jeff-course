"""Chapter 3: where AlexNet's parameters and arithmetic live, and the
parameter/compute landscape of LeNet-5, AlexNet, VGG and GoogLeNet.
All counts are computed here from the published layer shapes:
 AlexNet (Krizhevsky et al. 2012) with its two-GPU grouping (conv2, conv4, conv5
 see half the input channels), input taken as 227x227 so that conv1 gives 55x55;
 VGG-16/19 (Simonyan & Zisserman 2014), 224x224 input;
 GoogLeNet (Szegedy et al. 2014) from its table of branch widths (auxiliary
 classifiers excluded, biases ignored);
 LeNet-5 (LeCun et al. 1998), 32x32 input, C3 partial connection table."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")


def out(N, K, P, S):
    return (N + 2 * P - K) // S + 1


# ---------------- AlexNet layer table ----------------
alex = []
N = 227
for name, co, ci, K, S, P, G, pool in [("conv1", 96, 3, 11, 4, 0, 1, True),
                                        ("conv2", 256, 96, 5, 1, 2, 2, True),
                                        ("conv3", 384, 256, 3, 1, 1, 1, False),
                                        ("conv4", 384, 384, 3, 1, 1, 2, False),
                                        ("conv5", 256, 384, 3, 1, 1, 2, True)]:
    N = out(N, K, P, S)
    alex.append((f"{name}  {K}$\\times${K}, {co}  @ ${N}\\times{N}$", co * (ci // G * K * K + 1), N * N * co * ci // G * K * K))
    if pool:
        N = out(N, 3, 0, 2)
for name, ci, co in [("fc6", 9216, 4096), ("fc7", 4096, 4096), ("fc8", 4096, 1000)]:
    alex.append((f"{name}  {ci}$\\to${co}", co * (ci + 1), ci * co))
names = [a[0] for a in alex]
P = np.array([a[1] for a in alex], float); M = np.array([a[2] for a in alex], float)
print("AlexNet params", P.sum(), "MACs", M.sum())
print("conv share params", P[:5].sum() / P.sum(), "conv share MACs", M[:5].sum() / M.sum())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3), sharey=True)
y = np.arange(len(names))[::-1]
cols = [lm.ACCENT] * 5 + [lm.BLUE] * 3
a1.barh(y, P / 1e6, color=cols, height=0.68)
a2.barh(y, M / 1e6, color=cols, height=0.68)
for yy, p, m in zip(y, P, M):
    a1.text(p / 1e6 + 0.5, yy, f"{100 * p / P.sum():.1f}%", va="center", fontsize=7, color="#555555")
    a2.text(m / 1e6 + 3, yy, f"{100 * m / M.sum():.1f}%", va="center", fontsize=7, color="#555555")
a1.set_yticks(y); a1.set_yticklabels(names, fontsize=7.5)
a1.tick_params(axis="y", length=0); a2.tick_params(axis="y", length=0)
a1.set_xlabel("parameters (millions)")
a2.set_xlabel("multiply–adds per image (millions)")
a1.set_title("(a) where the parameters live", fontsize=8, loc="left")
a2.set_title("(b) where the arithmetic happens", fontsize=8, loc="left")
a1.set_xlim(0, 45); a2.set_xlim(0, 262)
fig.subplots_adjust(wspace=0.08)
lm.save(fig, __file__, "ch03_alexnet_cost")

# ---------------- landscape ----------------
def vgg(cfg):
    ci, N, p, m = 3, 224, 0, 0
    for c in cfg:
        if c == "M":
            N //= 2; continue
        p += c * (ci * 9 + 1); m += N * N * c * ci * 9; ci = c
    for a, b in [(7 * 7 * 512, 4096), (4096, 4096), (4096, 1000)]:
        p += b * (a + 1); m += a * b
    return p, m


v16 = vgg([64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"])
v19 = vgg([64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"])
inc = [(28, 192, 64, 96, 128, 16, 32, 32), (28, 256, 128, 128, 192, 32, 96, 64),
       (14, 480, 192, 96, 208, 16, 48, 64), (14, 512, 160, 112, 224, 24, 64, 64),
       (14, 512, 128, 128, 256, 24, 64, 64), (14, 512, 112, 144, 288, 32, 64, 64),
       (14, 528, 256, 160, 320, 32, 128, 128), (7, 832, 256, 160, 320, 32, 128, 128),
       (7, 832, 384, 192, 384, 48, 128, 128)]
gp = 64 * 3 * 49 + 192 * 64 * 9 + 64 * 64
gm = 112 * 112 * 64 * 3 * 49 + 56 * 56 * (192 * 64 * 9 + 64 * 64)
for N, ci, a, br, b, cr, c, d in inc:
    p = ci * a + ci * br + br * b * 9 + ci * cr + cr * c * 25 + ci * d
    gp += p; gm += N * N * p
gp += 1024 * 1000; gm += 1024 * 1000
lenet_p = 60000
lenet_m = 28 * 28 * 6 * 25 + 10 * 10 * 60 * 25 + 120 * 400 + 84 * 120
nets = [("LeNet-5", 1998, lenet_p, lenet_m, None),
        ("AlexNet", 2012, P.sum(), M.sum(), 15.3),
        ("VGG-16", 2014, v16[0], v16[1], None),
        ("VGG-19", 2014, v19[0], v19[1], None),
        ("GoogLeNet", 2014, gp, gm, 6.7)]
for n in nets:
    print(n[0], n[2], n[3])

fig, ax = lm.figure("text", aspect=0.62)
cmap = {1998: lm.GRAY, 2012: lm.ACCENT, 2014: lm.PURPLE}
for name, yr, p, m, e in nets:
    ax.scatter(m / 1e9, p / 1e6, s=48, color=cmap[yr], zorder=3, edgecolor="white", lw=0.8)
lab = {"LeNet-5": ((3.2e-4, 0.06), (1.3e-3, 0.016), "LeNet-5 (1998)\n60 thousand parameters\n0.33 million MACs\n(32$\\times$32 digits)"),
       "AlexNet": (None, (0.012, 260), "AlexNet (2012)\n61 M params\n0.72 G MACs"),
       "VGG-16": (None, (1.1, 700), "VGG-16 (2014): 138 M, 15.5 G"),
       "VGG-19": (None, (9, 12), "VGG-19 (2014)\n144 M, 19.6 G"),
       "GoogLeNet": (None, (3.5, 0.35), "GoogLeNet (2014)\n7.0 M, 1.6 G")}
for name, yr, p, m, e in nets:
    _, xyt, txt = lab[name]
    lm.annotate(ax, txt, xy=(m / 1e9, p / 1e6), xytext=xyt, color=cmap[yr])
ax.annotate("", xy=(0.6, 50), xytext=(4.5e-4, 0.075),
            arrowprops=dict(arrowstyle="-|>", color="#B0B4BA", lw=0.8, ls=(0, (3, 2)),
                            connectionstyle="arc3,rad=-0.12", shrinkA=6, shrinkB=6))
ax.text(1.3e-4, 3.0, "14 years:\n1,000$\\times$ the parameters,\n2,200$\\times$ the arithmetic",
        fontsize=7.5, color="#80858C", rotation=0, ha="left")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e-4, 1e2); ax.set_ylim(1e-2, 2e3)
ax.set_xlabel("multiply–adds per image (billions)")
ax.set_ylabel("parameters (millions)")
lm.save(fig, __file__, "ch03_landscape")
