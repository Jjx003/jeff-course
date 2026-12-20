"""Chapter 6, Section 5: why paging the KV cache helps.

Synthetic workload (seeded): the current length of each request's KV cache
(prompt plus tokens generated so far) is drawn from a log-normal with median
300 tokens, clipped to [8, 2048]. The KV pool is drawn as a grid of
512 blocks of 16 token slots (8,192 slots).
(a) Contiguous allocation: each request reserves a slab of the maximum
    length, 2,048 slots, when it starts. Dark = slots holding tokens, light =
    reserved but empty.
(b) Paged allocation with 16-token blocks: requests take blocks only as they
    need them, anywhere in the pool; only the last block of each request is
    partly empty.
(c) Fraction of allocated KV memory that holds real tokens, averaged over
    20,000 synthetic requests, against the block size, compared with
    max-length reservation.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(12)
MAXLEN, B = 2048, 16
COLS, ROWS = 64, 8
NBLK = COLS * ROWS


def draw_len(k):
    return np.clip(np.round(np.exp(rng.normal(np.log(300), 0.9, k))), 8, MAXLEN).astype(int)


palette = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD, lm.ACCENT]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], wspace=0.32, hspace=0.55)


def grid(ax, owner, fill, title):
    for b in range(NBLK):
        r, c = divmod(b, COLS)
        x, y = c, ROWS - 1 - r
        if owner[b] < 0:
            ax.add_patch(Rectangle((x, y), 1, 1, fc="#F3F3F3", ec="white", lw=0.4))
            continue
        col = palette[owner[b] % len(palette)]
        ax.add_patch(Rectangle((x, y), 1, 1, fc=col, alpha=0.25, ec="white", lw=0.4))
        if fill[b] > 0:
            ax.add_patch(Rectangle((x, y), fill[b], 1, fc=col, alpha=0.95, ec="none"))
    ax.set_xlim(0, COLS); ax.set_ylim(0, ROWS); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.3, pad=3)


# (a) contiguous: 4 slabs of 128 blocks
lens_a = draw_len(4)
owner = -np.ones(NBLK, int); fill = np.zeros(NBLK)
per = MAXLEN // B
for k, L in enumerate(lens_a):
    owner[k * per:(k + 1) * per] = k
    full, rem = divmod(L, B)
    fill[k * per:k * per + full] = 1.0
    if rem:
        fill[k * per + full] = rem / B
ax = fig.add_subplot(gs[0, 0])
used_a = lens_a.sum() / (4 * MAXLEN)
grid(ax, owner, fill, f"(a) contiguous: 4 requests, {used_a:.0%} of slots hold tokens")

# (b) paged: keep admitting requests while blocks remain, scattered placement
owner = -np.ones(NBLK, int); fill = np.zeros(NBLK)
free = list(rng.permutation(NBLK))
k, lens_b = 0, []
while True:
    L = draw_len(1)[0]
    nb = -(-L // B)
    if nb > len(free):
        break
    blocks = [free.pop() for _ in range(nb)]
    for i, b in enumerate(blocks):
        owner[b] = k
        fill[b] = 1.0 if i < nb - 1 else (L - (nb - 1) * B) / B
    lens_b.append(L); k += 1
ax = fig.add_subplot(gs[1, 0])
used_b = sum(lens_b) / NBLK / B
grid(ax, owner, fill, f"(b) paged: {k} requests, {used_b:.0%} of slots hold tokens")
print("contig lens", lens_a, used_a, "paged k", k, used_b)

# (c) utilisation vs block size
cx = fig.add_subplot(gs[:, 1])
Ls = draw_len(20000)
bs = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
util = [Ls.sum() / (np.ceil(Ls / b) * b).sum() for b in bs]
contig = Ls.sum() / (len(Ls) * MAXLEN)
cx.plot(bs, util, "-o", ms=3.2, color=lm.GREEN)
cx.axhline(contig, color=lm.CORAL, lw=1.2, ls="--")
cx.text(1.2, contig + 0.03, f"reserve 2,048: {contig:.0%}", fontsize=7.4, color=lm.CORAL)
i16 = list(bs).index(16)
cx.plot([16], [util[i16]], "o", ms=5, color=lm.GREEN, mfc="white", mew=1.2, zorder=5)
lm.annotate(cx, f"16-token blocks:\n{util[i16]:.0%}", (16, util[i16]), (1.5, 0.55), color=lm.GREEN)
cx.set_xscale("log", base=2)
cx.set_xticks([1, 4, 16, 64, 256]); cx.set_xticklabels(["1", "4", "16", "64", "256"])
cx.set_ylim(0, 1.05)
cx.set_xlabel("block size (tokens)")
cx.set_ylabel("memory holding tokens")
cx.set_title("(c) paging, any block size", loc="left", fontsize=8.3, pad=3)
print("util", dict(zip(bs, np.round(util, 3))), "contig", contig, "mean len", Ls.mean())
lm.save(fig, __file__, "ch06_paging")
