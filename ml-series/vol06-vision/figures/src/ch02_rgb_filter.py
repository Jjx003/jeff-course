"""Chapter 2: a three-channel filter at work on a synthetic colour image.

Each slice of the filter is cross-correlated with its own input channel; the
three partial maps are summed (plus bias) into ONE output feature map. The
filter's red slice is a left-to-right edge detector and its green slice is the
negative of that, so grey edges cancel while red/grey edges survive.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="AF601A")

# ---------------------------------------------------------------- the scene
S = 36
yy, xx = np.mgrid[0:S, 0:S]
img = np.full((S, S, 3), 0.55)
sq = (xx >= 4) & (xx < 15) & (yy >= 10) & (yy < 26)
img[sq] = [0.92, 0.92, 0.92]                      # light grey square
disk = (xx - 25.5) ** 2 + (yy - 18) ** 2 <= 6.8 ** 2
img[disk] = [0.88, 0.18, 0.14]                    # red disk

sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4.0
Wf = np.stack([sobel, -sobel, np.zeros((3, 3))])  # slices for R, G, B
bias = 0.0


def xcorr_valid(x, k):
    K = k.shape[0]
    H = x.shape[0] - K + 1
    out = np.zeros((H, H))
    for i in range(H):
        for j in range(H):
            out[i, j] = np.sum(x[i:i + K, j:j + K] * k)
    return out


parts = [xcorr_valid(img[:, :, c], Wf[c]) for c in range(3)]
total = parts[0] + parts[1] + parts[2] + bias
vmax = 0.6

chan_maps = [LinearSegmentedColormap.from_list(n, ["#FFFFFF", c])
             for n, c in [("r", "#B0281C"), ("g", "#2E7D32"), ("b", "#1F5FA8")]]
div = LinearSegmentedColormap.from_list("div", [lm.BLUE, "#F7F7F7", lm.ACCENT])
kdiv = LinearSegmentedColormap.from_list("kdiv", [lm.BLUE, "#FFFFFF", lm.ACCENT])

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.55))
# column x-positions (figure fractions)
cw = 0.135   # map width
kw = 0.075   # kernel width
rows_y = [0.66, 0.36, 0.06]
rh = 0.27
x_img, x_ch, x_k, x_part, x_out = 0.0, 0.205, 0.375, 0.495, 0.80

# input image
ax = fig.add_axes([x_img, 0.30, 0.17, 0.17 * 6.4 / 3.55])
ax.imshow(img, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("input image\n$3\\times36\\times36$", fontsize=8.5)

names = ["red", "green", "blue"]
for c in range(3):
    y = rows_y[c]
    a = fig.add_axes([x_ch, y, cw, rh])
    a.imshow(img[:, :, c], cmap=chan_maps[c], vmin=0, vmax=1, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#BBBBBB"); s.set_linewidth(0.5); s.set_visible(True)
    a.text(-0.08, 0.5, names[c], transform=a.transAxes, rotation=90,
           ha="center", va="center", fontsize=8.5)
    if c == 0:
        a.set_title("channels", fontsize=8.5)
    # star
    fig.text(x_ch + cw + 0.012, y + rh / 2, r"$\star$", fontsize=13, ha="center", va="center")
    # kernel slice
    k = fig.add_axes([x_k, y + (rh - 0.2) / 2, kw * 1.25, 0.2])
    k.imshow(Wf[c], cmap=kdiv, vmin=-0.6, vmax=0.6)
    for i in range(3):
        for j in range(3):
            v = Wf[c][i, j]
            txt = "0" if v == 0 else (f"{v:+.2g}".replace("+0.", "+.").replace("-0.", "\u2212.").replace("+", "+"))
            k.text(j, i, txt, ha="center", va="center", fontsize=7, color=lm.INK)
    k.set_xticks([]); k.set_yticks([])
    for s in k.spines.values():
        s.set_visible(True); s.set_color("#999999"); s.set_linewidth(0.5)
    if c == 0:
        k.set_title("filter slice", fontsize=8.5)
    fig.text(x_k + kw * 1.25 + 0.022, y + rh / 2, "=", fontsize=11, ha="center", va="center")
    p = fig.add_axes([x_part, y, cw, rh])
    p.imshow(parts[c], cmap=div, vmin=-vmax, vmax=vmax, interpolation="nearest")
    p.set_xticks([]); p.set_yticks([])
    for s in p.spines.values():
        s.set_color("#BBBBBB"); s.set_linewidth(0.5); s.set_visible(True)
    if c == 0:
        p.set_title("partial maps", fontsize=8.5)

# plus signs between partial maps, and a brace-ish arrow to the output
for y in rows_y[:2]:
    fig.text(x_part + cw / 2, y - 0.015, "+", fontsize=11, ha="center", va="center")
fig.patches.append(plt.Polygon([[x_part + cw + 0.035, 0.08], [x_part + cw + 0.035, 0.92]],
                               closed=False, transform=fig.transFigure, fill=False,
                               ec="#999999", lw=0.8))
fig.add_artist(plt.Line2D([x_part + cw + 0.035, x_out - 0.02], [0.5, 0.5],
                          transform=fig.transFigure, color="#999999", lw=0.8))
fig.text(x_out - 0.035, 0.53, "sum", fontsize=7.5, ha="center", va="bottom", color="#666666")
fig.add_artist(plt.Polygon([[x_out - 0.02, 0.515], [x_out - 0.006, 0.5], [x_out - 0.02, 0.485]],
                           closed=True, transform=fig.transFigure, color="#999999"))

o = fig.add_axes([x_out, 0.5 - 0.19, 0.19, 0.38])
im = o.imshow(total, cmap=div, vmin=-vmax, vmax=vmax, interpolation="nearest")
o.set_xticks([]); o.set_yticks([])
for s in o.spines.values():
    s.set_color("#999999"); s.set_linewidth(0.6); s.set_visible(True)
o.set_title("one output map\n$34\\times34$", fontsize=8.5)
o.text(0.5, -0.06, "grey square: silent\nred disk: lit up", transform=o.transAxes,
       ha="center", va="top", fontsize=8.5, color=lm.INK)
lm.save(fig, __file__, "ch02_rgb_filter")
print("max |total| on square region:", np.abs(total[5:30, 0:16]).max(),
      " max on disk:", np.abs(total[:, 16:]).max())
