"""Chapter 2: where the parameters live vs where the arithmetic happens,
for the small CIFAR-sized network of the chapter's worked example
(input 3x32x32; three blocks of two 3x3 convs + 2x2 max pool; FC 2048->256->10).
All numbers are computed from the layer shapes below."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

net = [("conv", 3, 32), ("conv", 32, 32), ("pool",), ("conv", 32, 64), ("conv", 64, 64), ("pool",),
       ("conv", 64, 128), ("conv", 128, 128), ("pool",), ("fc", 2048, 256), ("fc", 256, 10)]
H = 32
names, params, macs = [], [], []
k = 0
for L in net:
    if L[0] == "pool":
        H //= 2
        continue
    if L[0] == "conv":
        _, ci, co = L
        k += 1
        names.append(f"conv{k}  {ci}$\\to${co}  @ ${H}\\times{H}$")
        params.append(co * (ci * 9 + 1))
        macs.append(H * H * co * ci * 9)
    else:
        _, ci, co = L
        names.append(f"fc{k - 5}  {ci}$\\to${co}")
        k += 1
        params.append(co * (ci + 1))
        macs.append(ci * co)
params = np.array(params); macs = np.array(macs)
for n, p, m in zip(names, params, macs):
    print(f"{n:30s} {p:9d} {m:11d}")
print("totals", params.sum(), macs.sum())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), sharey=True)
y = np.arange(len(names))[::-1]
colors = [lm.ACCENT] * 6 + [lm.BLUE] * 2
a1.barh(y, params / 1e3, color=colors, height=0.68)
a2.barh(y, macs / 1e6, color=colors, height=0.68)
for yy, p, m in zip(y, params, macs):
    a1.text(p / 1e3 + 6, yy, f"{100 * p / params.sum():.1f}%", va="center", fontsize=7, color="#555555")
    pc = 100 * m / macs.sum()
    a2.text(m / 1e6 + 0.15, yy, f"{pc:.1f}%" if pc >= 0.05 else "<0.1%", va="center", fontsize=7, color="#555555")
a1.set_yticks(y); a1.set_yticklabels(names, fontsize=7.5)
a1.tick_params(axis="y", length=0)
a2.tick_params(axis="y", length=0)
a1.set_xlabel("parameters (thousands)")
a2.set_xlabel("multiply–adds per image (millions)")
a1.set_title("(a) where the parameters live", fontsize=8, loc="left")
a2.set_title("(b) where the arithmetic happens", fontsize=8, loc="left")
a1.set_xlim(0, 640); a2.set_xlim(0, 11.5)
fig.subplots_adjust(wspace=0.1)
lm.save(fig, __file__, "ch02_params_macs")
