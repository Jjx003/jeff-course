"""Chapter 2 helper: a real corpus and the n-gram language models of the chapter.

Corpus: Isaac Newton's *Opticks* (4th edition, 1730), a public-domain book of
about 100,000 words. The cleaned text (Project Gutenberg transcription with the
transcriber's notes, footnotes, figure markers and tables removed) is stored next
to this file as ch02_opticks.txt.gz, so every figure is reproducible offline.

Every figure in Chapter 2 that reports perplexities or samples uses this module,
so all of them describe the same corpus, the same train/validation/test split and
the same models.

Functions / classes
-------------------
sentences()            -> list of sentences, each a list of lower-case words
split()                -> (train, val, test) lists of sentences (contiguous blocks)
vocab(train, min_count)-> set of words kept; others become "<unk>"
NGramLM(n, train, ...) -> MLE / add-k / Jelinek-Mercer / interpolated Kneser-Ney
chars()                -> the corpus as one string over a-z and space

Running this file directly prints corpus statistics (no figure).
"""
from __future__ import annotations

import gzip
import math
import pathlib
import re
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
_ABBREV = {"fig", "figs", "prop", "props", "exper", "exp", "sect", "lect", "optic",
           "p", "pag", "pp", "viz", "defin", "theor", "prob", "obs", "cas", "ax",
           "part", "ibid", "c", "lib", "vol", "n", "no", "mr", "dr", "st", "sir"}


def raw_text() -> str:
    with gzip.open(HERE / "ch02_opticks.txt.gz", "rt", encoding="utf-8") as f:
        return f.read()


def tokenize(s: str) -> list[str]:
    s = re.sub(r"\d+(?:st|nd|rd|th|d)?\b", " ", s.lower())  # numerals such as 12th, 2d
    return re.findall(r"[a-z]+(?:'[a-z]+)*", s)


def sentences() -> list[list[str]]:
    text = re.sub(r"\s+", " ", raw_text())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    merged, buf = [], ""
    for p in parts:
        buf = (buf + " " + p).strip() if buf else p
        last = re.findall(r"([A-Za-z&]+)\.$", buf)
        if last and last[0].lower() in _ABBREV:
            continue
        merged.append(buf)
        buf = ""
    if buf:
        merged.append(buf)
    out = []
    for s in merged:
        letters = [c for c in s if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
            continue  # headings such as "PROP. I. THEOR. I."
        w = tokenize(s)
        if len(w) >= 4:
            out.append(w)
    return out


def split(block: int = 25):
    """Contiguous blocks of `block` sentences: 80% train, 10% validation, 10% test."""
    tr, va, te = [], [], []
    for i, s in enumerate(sentences()):
        b = (i // block) % 10
        (va if b == 8 else te if b == 9 else tr).append(s)
    return tr, va, te


def vocab(train, min_count: int = 2) -> set[str]:
    c = Counter(w for s in train for w in s)
    return {w for w, k in c.items() if k >= min_count} | {UNK, EOS}


def unkify(sents, V):
    return [[w if w in V else UNK for w in s] for s in sents]


def chars() -> str:
    """Corpus as a single string over the 27 symbols a-z and space (Shannon's alphabet)."""
    t = raw_text().lower().replace("'", "")
    t = re.sub(r"[^a-z]+", " ", t)
    return re.sub(r" +", " ", t).strip()


class NGramLM:
    """Word n-gram model over sentences padded with n-1 <s> and one </s>.

    method: "mle" | "add" (add-k, param=k) | "jm" (Jelinek-Mercer, param=lambda)
            | "kn" (interpolated Kneser-Ney, param=discount D)
    """

    def __init__(self, n, train, V, method="kn", param=0.75):
        self.n, self.V, self.method, self.param = n, V, method, param
        self.Vsize = len(V)  # predictable words (includes </s> and <unk>)
        self.c = [Counter() for _ in range(n + 1)]       # c[k][(h..., w)] raw counts, len k
        self.ctx = [Counter() for _ in range(n + 1)]     # ctx[k][h] = sum_w c(h,w), len(h)=k-1
        self.types = [Counter() for _ in range(n + 1)]   # N1+(h .) distinct followers
        self.cont = [Counter() for _ in range(n + 1)]    # N1+(. h w) continuation counts
        self.cont_ctx = [Counter() for _ in range(n + 1)]
        self.cont_types = [Counter() for _ in range(n + 1)]
        for s in train:
            toks = [BOS] * (n - 1) + s + [EOS]
            for i in range(n - 1, len(toks)):
                for k in range(1, n + 1):
                    g = tuple(toks[i - k + 1:i + 1])
                    self.c[k][g] += 1
        for k in range(1, n + 1):
            for g, v in self.c[k].items():
                self.ctx[k][g[:-1]] += v
                self.types[k][g[:-1]] += 1
                if k >= 2:
                    self.cont[k - 1][g[1:]] += 1  # distinct left extensions of g[1:]
        for k in range(1, n):
            for g, v in self.cont[k].items():
                self.cont_ctx[k][g[:-1]] += v
                self.cont_types[k][g[:-1]] += 1

    # ---- probabilities -------------------------------------------------
    def prob(self, w, h):
        h = tuple(h[-(self.n - 1):]) if self.n > 1 else ()
        m = self.method
        if m == "mle":
            ch = self.ctx[len(h) + 1][h]
            return self.c[len(h) + 1][h + (w,)] / ch if ch else 0.0
        if m == "add":
            k = self.param
            ch = self.ctx[len(h) + 1][h]
            return (self.c[len(h) + 1][h + (w,)] + k) / (ch + k * self.Vsize)
        if m == "jm":
            return self._jm(w, h)
        return self._kn(w, h, top=True)

    def _jm(self, w, h):
        lam = self.param
        if len(h) == 0:
            p1 = self.c[1][(w,)] / self.ctx[1][()]
            return lam * p1 + (1 - lam) / self.Vsize
        lower = self._jm(w, h[1:])
        ch = self.ctx[len(h) + 1][h]
        if ch == 0:
            return lower
        return lam * self.c[len(h) + 1][h + (w,)] / ch + (1 - lam) * lower

    def _kn(self, w, h, top):
        D = self.param
        k = len(h) + 1
        if top:
            cnt, ch, ty = self.c[k][h + (w,)], self.ctx[k][h], self.types[k][h]
        else:
            cnt, ch, ty = self.cont[k][h + (w,)], self.cont_ctx[k][h], self.cont_types[k][h]
        if k == 1:
            # lowest order, interpolated with the uniform distribution
            return max(cnt - D, 0) / ch + D * ty / ch / self.Vsize
        lower = self._kn(w, h[1:], top=False)
        if ch == 0:
            return lower
        return max(cnt - D, 0) / ch + D * ty / ch * lower

    def perplexity(self, sents):
        n = self.n
        logp, N, zeros = 0.0, 0, 0
        for s in sents:
            toks = [BOS] * (n - 1) + s + [EOS]
            for i in range(n - 1, len(toks)):
                p = self.prob(toks[i], toks[i - n + 1:i] if n > 1 else [])
                N += 1
                if p <= 0:
                    zeros += 1
                else:
                    logp += math.log(p)
        if zeros:
            return math.inf
        return math.exp(-logp / N)

    def next_dist(self, h):
        words = sorted(self.V)
        return {w: self.prob(w, list(h)) for w in words}


if __name__ == "__main__":
    tr, va, te = split()
    V = vocab(tr)
    print("sentences", len(tr), len(va), len(te))
    print("tokens", sum(map(len, tr)), sum(map(len, va)), sum(map(len, te)))
    print("vocab", len(V), "types", len({w for s in tr for w in s}))
    print("chars", len(chars()))
