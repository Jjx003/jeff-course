"""Chapter 9: anatomy of a cold start for a 16 GB model (8B parameters, bf16).

Weight-moving stages are computed from bytes / bandwidth:
  object storage over a 10 Gb/s network link = 1.25 GB/s  -> 12.8 s
  local NVMe SSD at 5 GB/s                                  -> 3.2 s
  host RAM -> GPU over PCIe 4.0 x16 at ~25 GB/s achieved     -> 0.64 s
Hatched stages are ASSUMED round numbers (they vary widely by provider and
engine): GPU node provisioning 120 s, container image pull 12 s, engine
start-up and warm-up 30 s (5 s when restored from a memory snapshot).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
W = 16.0  # GB
net = W / (10 / 8)     # 10 Gb/s = 1.25 GB/s
nvme = W / 5.0
pcie = W / 25.0
stages = {
    "provision": ("new GPU node", lm.GRAY, True),
    "image": ("pull image", lm.PURPLE, True),
    "net": ("weights: storage $\\to$ host", lm.CORAL, False),
    "nvme": ("weights: NVMe $\\to$ host", lm.GOLD, False),
    "pcie": ("host $\\to$ GPU (PCIe)", lm.BLUE, False),
    "init": ("engine start, warm-up", lm.ACCENT, True),
}
rows = [
    ("(1) scale up onto a new node", [("provision", 120), ("image", 12), ("net", net), ("pcie", pcie), ("init", 30)]),
    ("(2) warm node, image cached", [("net", net), ("pcie", pcie), ("init", 30)]),
    ("(3) weights cached on local NVMe", [("nvme", nvme), ("pcie", pcie), ("init", 30)]),
    ("(4) restore from memory snapshot", [("pcie", pcie), ("init", 5)]),
]
fig, ax = plt.subplots(figsize=(lm.WIDTHS["wide"], 2.4))
for i, (name, segs) in enumerate(rows):
    y = len(rows) - 1 - i
    x = 0
    for key, d in segs:
        lab, col, assumed = stages[key]
        ax.barh(y, d, left=x, height=0.55, color=col, alpha=0.35 if assumed else 0.85,
                hatch="////" if assumed else None, edgecolor="white", lw=0.6)
        x += d
    ax.text(x + 2, y, f"{x:.0f} s", va="center", fontsize=8)
    ax.text(-3, y, name, va="center", ha="right", fontsize=8)
# label weight stages on row 1 and 3
ax.annotate(f"16 GB at 10 Gb/s\n= 1.25 GB/s: {net:.1f} s", xy=(132 + net / 2, 3.28), xytext=(150, 3.62),
            fontsize=7.5, color=lm.CORAL, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=lm.CORAL, lw=0.7))
ax.annotate(f"NVMe at 5 GB/s: {nvme:.1f} s", xy=(nvme / 2, 1.28), xytext=(40, 1.62), fontsize=7.5,
            color="#9A6B12", ha="left", va="center", arrowprops=dict(arrowstyle="-", color=lm.GOLD, lw=0.7))
ax.annotate(f"PCIe: {pcie:.2f} s", xy=(pcie / 2, 0.28), xytext=(14, 0.62), fontsize=7.5, color=lm.BLUE,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color=lm.BLUE, lw=0.7))
ax.text(60, 3, "new GPU node (assumed 2 min)", fontsize=7.5, ha="center", va="center", color=lm.INK)
from matplotlib.patches import Patch
hs = [Patch(fc=lm.CORAL, alpha=0.85, ec="white", label="moving weights: bytes / bandwidth (computed)"),
      Patch(fc=lm.GRAY, alpha=0.35, hatch="////", ec="white", label="provisioning, image, start-up (assumed)")]
ax.legend(handles=hs, loc="lower right", fontsize=7.5, handlelength=1.6, frameon=False)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 200)
ax.set_ylim(-0.5, 4.05)
ax.set_xlabel("seconds until the replica can serve its first request")
lm.save(fig, __file__, "ch09_coldstart")
print(net, nvme, pcie, [sum(d for _, d in s) for _, s in rows])
