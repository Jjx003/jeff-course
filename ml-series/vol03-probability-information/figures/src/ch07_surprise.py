"""Chapter 7: surprise, entropy and coding.
Figures:
  ch07_surprise         - surprise -log2 p as a function of p, with everyday
                          events marked (coin, die, card, lottery-like odds).
  ch07_entropy_gallery  - (a) binary entropy H(theta); (b) four distributions
                          over eight outcomes, from certain to uniform, with H.
  ch07_blocks           - average Huffman code length per symbol when coding
                          blocks of n symbols from a 90/10 source, squeezed
                          between H and H + 1/n.
All values are computed exactly (Huffman codes are actually constructed)."""
import sys, pathlib, heapq, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def H(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def fig_surprise():
    fig, ax = lm.figure("text", aspect=0.5)
    p = np.logspace(-6.3, 0, 600)
    ax.plot(p, -np.log2(p), color=A, lw=2)
    ax.set_xscale("log")
    ax.set_xlim(10**-6.4, 40.0)
    ax.spines["bottom"].set_bounds(10**-6.4, 1.0)
    from matplotlib.ticker import FixedLocator
    ax.xaxis.set_minor_locator(FixedLocator([m * 10.0**e for e in range(-7, 0) for m in range(2, 10) if m * 10.0**e > 10**-6.4]))
    ax.set_ylim(0, 22)
    events = [(1 / 2, "a fair coin lands heads", 1.0, (0.75, 3.6)),
              (1 / 6, "a die shows six", math.log2(6), (0.2, 7.0)),
              (1 / 52, "a card is the ace of spades", math.log2(52), (2.5e-3, 11.2)),
              (1e-6, "a one-in-a-million event", math.log2(1e6), (1.2e-5, 19.2))]
    for pp, lab, s, (tx, ty) in events:
        ax.plot([pp, pp], [0, s], color="#999999", lw=0.6, ls=(0, (2, 2)))
        ax.scatter([pp], [s], color=lm.CORAL, s=22, zorder=5, edgecolor="white", lw=0.6)
        ax.annotate(f"{lab}\n{s:.2f} bits", xy=(pp, s), xytext=(tx, ty), fontsize=7.6, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.6, shrinkA=1, shrinkB=3,
                                    relpos=(0.0, 0.0)))
    ax.scatter([1], [0], color=lm.CORAL, s=22, zorder=5, edgecolor="white", lw=0.6, clip_on=False)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1])
    ax.set_xticklabels(["$10^{-6}$", "$10^{-4}$", "$0.01$", "$1$"])
    ax.set_xlabel(r"probability $p$ of the event (log scale)")
    ax.set_ylabel(r"surprise $\log_2(1/p)$ in bits")
    ax.text(3e-6, 2.0, "each halving of $p$ adds exactly one bit", fontsize=7.6, color=A, style="italic")
    lm.save(fig, __file__, "ch07_surprise")


def fig_entropy_gallery():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.55, 0.12, 1, 1, 1], height_ratios=[1, 1],
                          wspace=0.45, hspace=0.9)
    ax = fig.add_subplot(gs[:, 0])
    th = np.linspace(1e-6, 1 - 1e-6, 400)
    Hb = -(th * np.log2(th) + (1 - th) * np.log2(1 - th))
    ax.fill_between(th, 0, Hb, color=A, alpha=0.08, lw=0)
    ax.plot(th, Hb, color=A, lw=2)
    for t, lab, off in [(0.5, "fair coin\n1 bit", (0.5, 1.12)), (0.9, None, None), (0.99, None, None)]:
        h = H([t, 1 - t])
        ax.scatter([t], [h], color=lm.CORAL, s=18, zorder=5, edgecolor="white", lw=0.5)
    ax.text(0.5, 1.06, "fair coin: 1 bit", ha="center", fontsize=7.6, color="#333333")
    lm.annotate(ax, f"90/10 coin:\n{H([.9,.1]):.2f} bits", xy=(0.9, H([.9, .1])), xytext=(0.27, 0.42))
    lm.annotate(ax, f"99/1 coin:\n{H([.99,.01]):.2f} bits", xy=(0.99, H([.99, .01])), xytext=(0.36, 0.08))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.2)
    ax.set_xlabel(r"$\theta = P(\mathrm{heads})$")
    ax.set_ylabel(r"$H$ (bits)")
    ax.set_yticks([0, 0.5, 1])
    ax.set_title(r"(a) a coin: $H(\theta)$", fontsize=8.5, loc="left")
    dists = [
        ("certain", np.array([1, 0, 0, 0, 0, 0, 0, 0], float)),
        ("two-way", np.array([0.47, 0.47, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])),
        ("peaked", np.array([0.72, 0.12, 0.06, 0.04, 0.03, 0.015, 0.01, 0.005])),
        ("lopsided", np.array([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.0078125])),
        ("spread", np.array([0.2, 0.18, 0.16, 0.14, 0.11, 0.09, 0.07, 0.05])),
        ("uniform", np.full(8, 1 / 8)),
    ]
    cols = [lm.GRAY, lm.BLUE, lm.PURPLE, lm.GOLD, lm.CORAL, A]
    k = np.arange(1, 9)
    for i, ((name, p), c) in enumerate(zip(dists, cols)):
        r, cc = divmod(i, 3)
        a = fig.add_subplot(gs[r, 2 + cc])
        p = p / p.sum()
        a.bar(k, p, width=0.72, color=c, alpha=0.9)
        a.set_ylim(0, 1.0)
        a.set_xticks([]); a.set_yticks([0, 0.5, 1] if cc == 0 else [])
        if cc == 0:
            a.set_yticklabels(["0", ".5", "1"], fontsize=7)
        a.set_title(f"{name}: $H={abs(H(p)):.2f}$", fontsize=8, loc="left", pad=2)
        a.spines["bottom"].set_color("#bbbbbb")
    fig.text(0.39, 1.03, "(b) eight outcomes: from certain (0 bits) to uniform (3 bits)", fontsize=8.5,
             va="top")
    lm.save(fig, __file__, "ch07_entropy_gallery")
    for name, p in dists:
        print(name, H(p / p.sum()))


def huffman_lengths(probs):
    heap = [(q, i, [i]) for i, q in enumerate(probs)]
    heapq.heapify(heap)
    L = np.zeros(len(probs))
    c = len(probs)
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap)
        for j in a[2] + b[2]:
            L[j] += 1
        heapq.heappush(heap, (a[0] + b[0], c, a[2] + b[2])); c += 1
    return L


def fig_blocks():
    th = 0.9
    h = H([th, 1 - th])
    ns = np.arange(1, 11)
    avg = []
    for n in ns:
        probs = []
        for k in range(n + 1):
            probs += [th ** k * (1 - th) ** (n - k)] * math.comb(n, k)
        probs = np.array(probs)
        L = huffman_lengths(probs)
        avg.append((probs * L).sum() / n)
    avg = np.array(avg)
    fig, ax = lm.figure("text", aspect=0.48)
    nn = np.linspace(1, 10.3, 200)
    ax.fill_between(nn, h, h + 1 / nn, color=A, alpha=0.10, lw=0)
    ax.plot(nn, h + 1 / nn, color=A, lw=0.8, ls=(0, (3, 2)))
    ax.axhline(h, color=A, lw=1.2)
    ax.plot(ns, avg, color=lm.CORAL, lw=1.2, marker="o", ms=4.5, mec="white", mew=0.6)
    ax.text(1.0, h - 0.036, f"entropy $H = {h:.3f}$ bits: no code can do better on average", va="center",
            fontsize=7.8, color=A)
    ax.text(3.2, h + 1 / 3.2 + 0.03, r"$H + 1/n$", fontsize=7.8, color=A)
    lm.annotate(ax, "one symbol at a time:\n1 bit per symbol", xy=(1, 1.0), xytext=(3.3, 0.95),
                color=lm.CORAL)
    lm.annotate(ax, "blocks of 10:\n%.3f bits per symbol" % avg[-1], xy=(10, avg[-1]),
                xytext=(7.2, 0.68), color=lm.CORAL)
    ax.set_xlim(0.6, 10.5); ax.set_ylim(0.4, 1.08)
    ax.set_xticks(ns)
    ax.set_xlabel(r"block length $n$ (symbols coded together)")
    ax.set_ylabel("bits per symbol")
    ax.spines["bottom"].set_bounds(1, 10)
    lm.save(fig, __file__, "ch07_blocks")
    print("blocks", h, avg)


if __name__ == "__main__":
    fig_surprise()
    fig_entropy_gallery()
    fig_blocks()
