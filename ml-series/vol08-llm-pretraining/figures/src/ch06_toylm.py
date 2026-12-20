"""Chapter 6 helper: a small, real language model to decode from.

Corpus: Isaac Newton's *Opticks* (1730), public domain, the same cleaned text
used in Volume 7 (stored next to this file as ch06_opticks.txt.gz so the
volume is self-contained).  Tokens are lower-case words plus the punctuation
marks . , ; : and the text is treated as one continuous stream, the way a
language model sees a document.  The first 90% of the stream is training
data, the last 10% is held-out "human text".

Model: an interpolated Kneser-Ney trigram (discount 0.75) combined with a
Bayesian *copy cache*: if the current two-word context has already occurred
earlier in the text being read (prompt + generation), the words that followed
it there are counted, and the prediction is the posterior predictive of a
Dirichlet prior centred on the trigram distribution,

    p(w | context) = (n_ctx(w) + kappa * p_KN(w | u, v)) / (n_ctx + kappa).

The cache is a crude stand-in for the copying ability of real Transformers
(induction heads, Chapter 8).  It makes repeated text ever more probable the
more often it has been repeated, which is the self-reinforcing loop behind
degenerate repetition in real models.

This file is a library (imported by the ch06 figure scripts); running it
prints model statistics only.
"""
from __future__ import annotations

import gzip
import pathlib
import re
from collections import Counter, defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
D_KN = 0.75
KAPPA = 16.0         # tuned on held-out text (see __main__)
PUNCT = {".", ",", ";", ":"}


def tokens() -> list[str]:
    t = gzip.open(HERE / "ch06_opticks.txt.gz", "rt", encoding="utf-8").read()
    t = t.lower()
    t = re.sub(r"\d+(?:st|nd|rd|th|d)?\b", " ", t)
    toks = re.findall(r"[a-z]+(?:'[a-z]+)*|[.,;:]", t)
    # drop runs of punctuation left behind by removed numerals / headings
    out = []
    for w in toks:
        if w in PUNCT and out and out[-1] in PUNCT:
            continue
        out.append(w)
    return out


class ToyLM:
    def __init__(self, min_count: int = 2, kappa: float = KAPPA):
        toks = tokens()
        cut = int(0.9 * len(toks))
        tr_raw, self.heldout_raw = toks[:cut], toks[cut:]
        c = Counter(tr_raw)
        self.vocab = sorted(w for w, k in c.items() if k >= min_count) + ["<unk>"]
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.unk = self.idx["<unk>"]
        self.train = np.array([self.idx.get(w, self.unk) for w in tr_raw])
        self.heldout = np.array([self.idx.get(w, self.unk) for w in self.heldout_raw])
        self.kappa = kappa
        self._fit(self.train)
        self._cache = {}

    # ----- interpolated Kneser-Ney trigram ---------------------------------
    def _fit(self, x):
        V = self.V
        tri = Counter(zip(x[:-2], x[1:-1], x[2:]))
        bi = Counter(zip(x[:-1], x[1:]))
        # continuation counts
        cont_bi = Counter()      # N1+(. v w)
        for (u, v, w) in tri:
            cont_bi[(v, w)] += 1
        cont_uni = Counter()     # N1+(. w)
        for (v, w) in bi:
            cont_uni[w] += 1
        n_bigram_types = len(bi)
        p1 = np.full(V, 0.0)
        for w, k in cont_uni.items():
            p1[w] = k
        p1 = np.maximum(p1 - D_KN, 0) / n_bigram_types
        p1 += (1 - p1.sum()) / V           # interpolate with uniform
        self.p1 = p1
        # bigram level (continuation counts)
        self.bi_follow = defaultdict(dict)   # v -> {w: N1+(. v w)}
        for (v, w), k in cont_bi.items():
            self.bi_follow[v][w] = k
        # trigram level (raw counts)
        self.tri_follow = defaultdict(dict)  # (u,v) -> {w: c}
        for (u, v, w), k in tri.items():
            self.tri_follow[(u, v)][w] = k

    def _p2(self, v):
        f = self.bi_follow.get(v)
        if not f:
            return self.p1
        ws = np.fromiter(f.keys(), int)
        ks = np.fromiter(f.values(), float)
        tot = ks.sum()
        p = (D_KN * len(ks) / tot) * self.p1
        p[ws] += np.maximum(ks - D_KN, 0) / tot
        return p

    def p_kn(self, u, v):
        key = (u, v)
        if key in self._cache:
            return self._cache[key]
        f = self.tri_follow.get(key)
        lower = self._p2(v)
        if not f:
            p = lower
        else:
            ws = np.fromiter(f.keys(), int)
            ks = np.fromiter(f.values(), float)
            tot = ks.sum()
            p = (D_KN * len(ks) / tot) * lower
            p[ws] += np.maximum(ks - D_KN, 0) / tot
        if len(self._cache) < 200000:
            self._cache[key] = p
        return p

    # ----- full model: trigram + copy cache --------------------------------
    def next_dist(self, hist, cache_index=None):
        """Next-token distribution given the token ids read so far.

        cache_index: optional dict (u,v) -> Counter of followers, kept up to
        date by the caller for speed; if None it is rebuilt from hist.
        """
        u, v = hist[-2], hist[-1]
        p = self.p_kn(u, v)
        if self.kappa is None:
            return p
        if cache_index is None:
            cache_index = build_index(hist)
        f = cache_index.get((u, v))
        if not f:
            return p
        n = sum(f.values())
        q = self.kappa * p            # a new array; p (cached) is untouched
        for w, k in f.items():
            q[w] += k
        return q / (n + self.kappa)

    def encode(self, words):
        return [self.idx.get(w, self.unk) for w in words]

    def decode(self, ids):
        out = []
        cap = True
        for i in ids:
            w = self.vocab[i]
            if w in PUNCT:
                if out:
                    out[-1] += w
                cap = w == "."
                continue
            out.append(w.capitalize() if (cap or w == "i") else w)
            cap = False
        return " ".join(out)

    def logprobs(self, ids, start=2):
        """Per-token log-probabilities of ids[start:] given everything before."""
        idx = build_index(ids[:start])
        lp = []
        for t in range(start, len(ids)):
            p = self.next_dist(ids[:t], idx)
            lp.append(np.log(p[ids[t]]))
            idx.setdefault((ids[t - 2], ids[t - 1]), Counter())[ids[t]] += 1
        return np.array(lp)


def build_index(hist):
    idx = {}
    for t in range(2, len(hist)):
        idx.setdefault((hist[t - 2], hist[t - 1]), Counter())[hist[t]] += 1
    return idx


# ----- decoding rules ------------------------------------------------------
def apply_temperature(p, tau):
    if tau == 0:
        q = np.zeros_like(p)
        q[np.argmax(p)] = 1.0
        return q
    with np.errstate(divide="ignore"):
        z = np.log(p) / tau          # zero-probability tokens stay at -inf
    z -= z.max()
    q = np.exp(z)
    return q / q.sum()


def top_k(p, k):
    q = np.zeros_like(p)
    keep = np.argpartition(-p, k - 1)[:k]
    q[keep] = p[keep]
    return q / q.sum()


def top_p(p, top):
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, top) + 1)   # smallest set with mass >= top
    q = np.zeros_like(p)
    keep = order[:n]
    q[keep] = p[keep]
    return q / q.sum()


def no_unk(lm, p):
    """Generation never emits <unk> (as real systems never emit padding)."""
    p = p.copy()
    p[lm.unk] = 0.0
    return p / p.sum()


def generate(lm, prompt_ids, n_new, rule, rng):
    """rule: function p -> q (a distribution to sample from)."""
    ids = list(prompt_ids)
    idx = build_index(ids)
    for _ in range(n_new):
        q = rule(no_unk(lm, lm.next_dist(ids, idx)))
        w = int(rng.choice(lm.V, p=q)) if q.max() < 1 else int(np.argmax(q))
        idx.setdefault((ids[-2], ids[-1]), Counter())[w] += 1
        ids.append(w)
    return ids


def beam_search(lm, prompt_ids, n_new, width):
    beams = [(0.0, list(prompt_ids))]
    for _ in range(n_new):
        cand = []
        for s, ids in beams:
            lp = np.log(no_unk(lm, lm.next_dist(ids)) + 1e-300)
            best = np.argpartition(-lp, width - 1)[:width]
            for w in best:
                cand.append((s + lp[w], ids + [int(w)]))
        cand.sort(key=lambda c: -c[0])
        beams = cand[:width]
    return beams[0][1]


if __name__ == "__main__":
    lm0 = ToyLM(kappa=None)
    print("vocab", lm0.V, "train", len(lm0.train), "heldout", len(lm0.heldout))
    h = list(lm0.heldout[:6000])
    lp = lm0.logprobs(h)
    print("trigram KN heldout ppl", np.exp(-lp.mean()))
    for k in [1, 2, 4, 8, 16, 32]:
        lm0.kappa = k
        lp = lm0.logprobs(h)
        print("kappa", k, "ppl", np.exp(-lp.mean()))
