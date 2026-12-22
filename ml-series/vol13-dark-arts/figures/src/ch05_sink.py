"""Figure: does the organism grow an attention sink on position 0?
Four-block pre-norm organism, 600 steps at the default learning rate; attention
maps averaged over 64 held-out windows."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ch05_lib as L  # noqa: E402
import lmstyle as lm  # noqa: E402
import numpy as np  # noqa: E402

res = L.load("sink") or L.sweep("sink", L.sink_runs())
r = res["pre_lr0.003_long"]
lm.setup(accent=L.ACCENT)
end, init = r["diag_end"], r["diag_init"]
col0 = np.array(end["attn_col0"])          # (L, h, T)
Lr, H, T = col0.shape
t = np.arange(T)
q = slice(16, T)
share = col0[:, :, q].mean(-1)              # (L, h)
uni = (1.0 / (t + 1))[q].mean()
print("uniform share", uni)
print("share by layer/head\n", np.round(share, 3))

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], lm.WIDTHS["wide"] * 0.34))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.2, 1.0], wspace=0.48)

# (a) every model trained for this chapter: largest share of attention on position 0
ax = fig.add_subplot(gs[0])
allres = {}
for name in ("placement", "spikes", "qkg", "sink"):
    for k, v in L.load(name).items():
        if v.get("diag_end"):
            c = np.array(v["diag_end"]["attn_col0"])[1:, :, 16:].mean(-1)   # blocks 2.., queries 16..63
            allres[k] = c.max()
vals = np.sort(np.array(list(allres.values())))
ax.axhspan(0.5, 1.0, color=lm.CORAL, alpha=0.12, lw=0)
ax.text(0.5, 0.62, "a sink would be here", color=lm.CORAL, fontsize=7.5, transform=ax.get_yaxis_transform(), ha="center")
ax.axhline(uni, color=lm.GRAY, ls="--", lw=1)
ax.text(len(vals) - 0.5, uni * 0.62, "uniform", color=lm.GRAY, fontsize=7.5, ha="right")
ax.plot(np.arange(len(vals)), vals, "o", color=lm.ACCENT, ms=3.5)
ax.set_yscale("log")
ax.set_ylim(0.008, 1.0)
ax.set_xticks([])
ax.set_xlabel(f"the {len(vals)} trained models, sorted")
ax.set_ylabel("largest share on position 0")
ax.set_title("(a) every model", loc="left")
print("models", len(vals), "max", vals.max())

# (b) share of attention on position 0, every head of the sink model, vs query position
ax = fig.add_subplot(gs[1])
for l in range(Lr):
    for h in range(H):
        ax.plot(t[1:], col0[l, h, 1:], color=lm.ACCENT, lw=0.7, alpha=0.6)
ax.plot(t[1:], 1 / (t[1:] + 1), color=lm.GRAY, ls="--", lw=1.3)
ax.set_yscale("log")
ax.set_xlabel("query position $t$")
ax.set_ylabel("attention on position 0")
lm.annotate(ax, "uniform, $1/(t+1)$", (30, 1 / 31), (26, 0.25), color=lm.INK)
ax.set_title("(b) all 16 heads, one model", loc="left")

# (c) stream size by position after the last block, init vs trained
ax = fig.add_subplot(gs[2])
for d, col in ((init, lm.GRAY), (end, lm.ACCENT)):
    v = np.array(d["stream_max_by_pos"][-1])
    ax.plot(t, v, color=col, lw=1.4)
ax.text(45, 5.0, "trained", color=lm.ACCENT, fontsize=7.5, ha="center")
ax.text(32, 0.17, "initialisation", color=lm.GRAY, fontsize=7.5, ha="center")
lm.annotate(ax, "position 0", (0.5, np.array(end["stream_max_by_pos"][-1])[0]), (10, 2.0), color=lm.INK)
ax.set_xlabel("position")
ax.set_ylabel(r"largest $|x_i|$ in the stream")
ax.set_yscale("log")
ax.set_title("(c) the stream, last block", loc="left")
lm.save(fig, __file__, "ch05_sink")
