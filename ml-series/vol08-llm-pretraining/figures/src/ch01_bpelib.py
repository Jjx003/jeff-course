"""Chapter 1 helper (not a figure): a small, honest byte-level BPE tokenizer.

Used by the ch01_* figure scripts. Running this file directly just trains a
tokenizer on the bundled corpus and prints a few statistics.

Corpus: ch01_corpus.txt.gz is a frozen snapshot of the English prose of
Volumes 1-3 of this series (LaTeX stripped), about 160k words. It stands in
for web text, which we do not have offline.
"""
from __future__ import annotations

import gzip
import heapq
import pathlib
import re
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent

# GPT-2-style pre-tokenizer, written for Python's built-in `re`:
# contractions | optional space + letters | optional space + digits |
# optional space + punctuation run | whitespace.
PRETOK = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+")


def load_corpus() -> str:
    with gzip.open(HERE / "ch01_corpus.txt.gz", "rt", encoding="utf-8") as f:
        return f.read()


def pretokenize(text: str) -> list[str]:
    return PRETOK.findall(text)


class BPE:
    """Byte-level BPE. Token ids 0..255 are the raw bytes; merge k makes id 256+k."""

    def __init__(self):
        self.merges: list[tuple[int, int]] = []
        self.counts: list[int] = []          # pair count at the moment of each merge
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ---------------- training ----------------
    def train(self, text: str, num_merges: int, digits_split: bool = False):
        words = Counter(pretokenize(text))
        seqs = [list(w.encode("utf-8")) for w in words]
        freq = [words[w] for w in words]
        pair_count: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)

        def blocked(a, b):
            # optional rule (as in some modern tokenizers): never merge digits
            return digits_split and (self._isdigit(a) or self._isdigit(b))

        for i, s in enumerate(seqs):
            for a, b in zip(s, s[1:]):
                if blocked(a, b):
                    continue
                pair_count[(a, b)] += freq[i]
                where[(a, b)].add(i)
        heap = [(-c, p) for p, c in pair_count.items()]
        heapq.heapify(heap)
        while len(self.merges) < num_merges and heap:
            negc, p = heapq.heappop(heap)
            if pair_count.get(p, 0) != -negc or -negc <= 0:
                continue                      # stale heap entry
            new = 256 + len(self.merges)
            self.merges.append(p)
            self.counts.append(-negc)
            self.vocab[new] = self.vocab[p[0]] + self.vocab[p[1]]
            touched: dict[tuple[int, int], int] = {}
            for i in list(where[p]):
                s, f = seqs[i], freq[i]
                for a, b in zip(s, s[1:]):
                    if blocked(a, b):
                        continue
                    pair_count[(a, b)] -= f
                    touched[(a, b)] = 1
                s2, j = [], 0
                while j < len(s):
                    if j < len(s) - 1 and s[j] == p[0] and s[j + 1] == p[1]:
                        s2.append(new); j += 2
                    else:
                        s2.append(s[j]); j += 1
                seqs[i] = s2
                for a, b in zip(s2, s2[1:]):
                    if blocked(a, b):
                        continue
                    pair_count[(a, b)] += f
                    where[(a, b)].add(i)
                    touched[(a, b)] = 1
            for q in touched:
                if pair_count[q] > 0:
                    heapq.heappush(heap, (-pair_count[q], q))
            pair_count.pop(p, None)
        return self

    def _isdigit(self, t):
        b = self.vocab[t]
        return any(48 <= c <= 57 for c in b)

    # ---------------- encoding ----------------
    def truncated(self, k: int) -> "BPE":
        """The same tokenizer but keeping only its first k merges."""
        t = BPE()
        t.merges = self.merges[:k]
        t.counts = self.counts[:k]
        for i, p in enumerate(t.merges):
            t.vocab[256 + i] = t.vocab[p[0]] + t.vocab[p[1]]
        return t

    def encode_word(self, w: str) -> list[int]:
        rank = getattr(self, "_rank", None)
        if rank is None or len(rank) != len(self.merges):
            rank = self._rank = {p: i for i, p in enumerate(self.merges)}
        s = list(w.encode("utf-8"))
        while len(s) > 1:
            best = min(((rank.get((a, b), 1 << 30), j) for j, (a, b) in enumerate(zip(s, s[1:]))))
            r, j = best
            if r == 1 << 30:
                break
            s = s[:j] + [256 + r] + s[j + 2:]
        return s

    def encode(self, text: str) -> list[int]:
        out = []
        for w in pretokenize(text):
            out.extend(self.encode_word(w))
        return out

    def pieces(self, text: str) -> list[bytes]:
        return [self.vocab[t] for t in self.encode(text)]


def show(b: bytes) -> str:
    """Printable form of a token: leading space shown as an open box."""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return "<" + " ".join(f"{c:02X}" for c in b) + ">"
    return s.replace(" ", "\u2423")


if __name__ == "__main__":
    import time
    text = load_corpus()
    t0 = time.time()
    bpe = BPE().train(text, 2000)
    print(f"trained 2000 merges in {time.time() - t0:.1f}s")
    print("first 30 merges:", [show(bpe.vocab[256 + i]) for i in range(30)])
    n = len(bpe.encode(text))
    print("bytes", len(text.encode()), "tokens", n)


# ---------------- drawing helper shared by the figure scripts ----------------
CHIP_COLORS = ["#E8EEF6", "#F6E9E4", "#E7F3EA", "#EFEAF6", "#F8F0DC"]
CHIP_EDGES = ["#2E86AB", "#E4572E", "#3BA55C", "#7768AE", "#E1A729"]


def draw_chips(ax, x, y, labels, fontsize=7.2, h=0.25, pad=0.10, charw=0.118,
               gap=0.05, colors=None, edges=None, mono=True, minw=0.0, alpha=1.0,
               text_color="#2B2B2B"):
    """Draw a row of rounded 'token chips' starting at (x, y) in data units
    where 1 unit = 1 inch (use an axes with equal inch scaling). Returns end x."""
    from matplotlib.patches import FancyBboxPatch
    colors = colors or CHIP_COLORS
    edges = edges or CHIP_EDGES
    fam = "DejaVu Sans Mono" if mono else None
    for i, lab in enumerate(labels):
        w = max(minw, charw * max(1, len(lab)) + 2 * pad)
        c = colors[i % len(colors)]
        e = edges[i % len(edges)]
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.045",
                                    fc=c, ec=e, lw=0.6, alpha=alpha))
        ax.text(x + w / 2, y - 0.01, lab, ha="center", va="center",
                fontsize=fontsize, family=fam, color=text_color)
        x += w + gap
    return x
