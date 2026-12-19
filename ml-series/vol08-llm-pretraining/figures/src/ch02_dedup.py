"""Chapter 2: near-duplicate detection with MinHash and LSH banding.

Figure ch02_dedup:
  (a) MinHash estimates of Jaccard similarity for three pairs of sets with exact
      similarity 0.2, 0.5, 0.8 (sets of 1000 shingle IDs in the union), as the number
      of hash functions k grows. Hashes are h(x) = (a x + b) mod p with random a, b
      and p = 2^31 - 1. Band: true J +/- one standard deviation sqrt(J(1-J)/k).
  (b) LSH banding: probability that a pair with similarity s becomes a candidate,
      1 - (1 - s^r)^b, for several (b, r) with b*r = 100 hash functions.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
P = 2 ** 31 - 1
rng = np.random.default_rng(7)
kmax = 400
a = rng.integers(1, P, kmax, dtype=np.int64)
b = rng.integers(0, P, kmax, dtype=np.int64)


def signature(S):
    S = np.array(sorted(S), dtype=np.int64)
    return ((a[:, None] * S[None, :] + b[:, None]) % P).min(1)


fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.2),
                              gridspec_kw=dict(wspace=0.55))
k = np.arange(1, kmax + 1)
universe = rng.choice(10 ** 7, 1000, replace=False)
for J, col in [(0.8, A), (0.5, lm.CORAL), (0.2, lm.BLUE)]:
    n_both = int(J * 1000)
    n_a = (1000 - n_both) // 2
    Aset = set(universe[:n_both + n_a])
    Bset = set(universe[:n_both]) | set(universe[n_both + n_a:])
    Jtrue = len(Aset & Bset) / len(Aset | Bset)
    match = signature(Aset) == signature(Bset)
    est = np.cumsum(match) / k
    sd = np.sqrt(Jtrue * (1 - Jtrue) / k)
    ax.fill_between(k, Jtrue - sd, Jtrue + sd, color=col, alpha=0.13, lw=0)
    ax.plot(k, est, color=col, lw=1.1)
    ax.axhline(Jtrue, color=col, lw=0.6, ls=(0, (3, 2)))
    ax.text(kmax * 1.02, Jtrue, f"$J={Jtrue:.1f}$", color=col, fontsize=7.5, va="center")
    print("J", Jtrue, "est@100", est[99], "est@400", est[-1])
ax.set_xscale("log")
ax.set_xlim(1, kmax)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel("number of hash functions $k$")
ax.set_ylabel("estimated similarity")
ax.set_title("(a) MinHash estimates", fontsize=8.5, loc="left")

s = np.linspace(0, 1, 400)
for (bb, rr), col, lab_s in [((50, 2), lm.GOLD, 0.06), ((20, 5), A, 0.36), ((10, 10), lm.BLUE, 0.88)]:
    ps = 1 - (1 - s ** rr) ** bb
    ax2.plot(s, ps, color=col, lw=1.6)
    thr = (1 / bb) ** (1 / rr)
    ax2.plot([thr], [1 - (1 - thr ** rr) ** bb], "o", color=col, ms=3)
    print(bb, rr, "threshold", thr)
ax2.text(0.02, 0.88, "$b=50,\\ r=2$", color=lm.GOLD, fontsize=7.5)
ax2.text(0.09, 0.24, "$b=20,\\ r=5$", color=A, fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
ax2.text(0.84, 0.22, "$b=10,$\n$r=10$", color=lm.BLUE, fontsize=7.5)
ax2.plot(s, s, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1.03)
ax2.set_xlabel("true similarity $s$")
ax2.set_ylabel("prob. pair is a candidate")
ax2.set_title("(b) LSH banding", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch02_dedup")
