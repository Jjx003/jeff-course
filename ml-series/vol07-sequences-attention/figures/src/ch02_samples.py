"""Chapter 2: Shannon's approximations to English, redone on Newton's Opticks.

Samples from character n-gram models (27 symbols: a-z and space) and word
n-gram models (maximum likelihood, no smoothing), all trained on the whole book.
Produces ch02_samples.pdf, a two-panel "text figure". Also prints, for each word
sample, the longest run of consecutive words copied verbatim from the book.
"""
import sys, pathlib, textwrap
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter, defaultdict
import numpy as np
import lmstyle as lm
from ch02_corpus import sentences, chars, BOS, EOS

lm.setup(accent="7B241C")
rng = np.random.default_rng(2)
T = chars()
ALPH = list("abcdefghijklmnopqrstuvwxyz ")


def char_sample(n, L=92):
    if n == 0:
        return "".join(rng.choice(ALPH, L))
    cnt = defaultdict(Counter)
    for i in range(n - 1, len(T)):
        cnt[T[i - n + 1:i]][T[i]] += 1
    j = rng.integers(len(T) - n)
    s = T[j:j + n - 1] if n > 1 else ""
    out = ""
    while len(out) < L:
        d = cnt[s[len(s) - (n - 1):] if n > 1 else ""]
        ks = list(d)
        p = np.array([d[k] for k in ks], float)
        c = ks[rng.choice(len(ks), p=p / p.sum())]
        s += c
        out += c
    return out.strip()


S = sentences()
flat = [w for s in S for w in s + ["."]]


def word_sample(n, L=30):
    cnt = defaultdict(Counter)
    for s in S:
        t = [BOS] * (n - 1) + s + [EOS]
        for i in range(n - 1, len(t)):
            cnt[tuple(t[i - n + 1:i])][t[i]] += 1
    h, out = [BOS] * (n - 1), []
    while len(out) < L:
        d = cnt[tuple(h[len(h) - (n - 1):]) if n > 1 else ()]
        ks = list(d)
        p = np.array([d[k] for k in ks], float)
        w = ks[rng.choice(len(ks), p=p / p.sum())]
        if w == EOS:
            out.append(".")
            h = [BOS] * (n - 1)
            continue
        out.append(w)
        h.append(w)
    return out


def longest_copy(sample):
    """Length and start of the longest run of `sample` found verbatim in the book."""
    text = " " + " ".join(flat) + " "
    best, start = 0, 0
    for i in range(len(sample)):
        for j in range(i + best + 1, len(sample) + 1):
            if " " + " ".join(sample[i:j]) + " " in text:
                best, start = j - i, i
            else:
                break
    return best, start


cs = [(n, char_sample(n)) for n in (0, 1, 2, 3, 4, 6)]
ws = [(n, word_sample(n)) for n in (1, 2, 3, 4)]
for n, s in cs:
    print("char", n, s)
for n, s in ws:
    print("word", n, " ".join(s), "| longest verbatim run:", longest_copy(s)[0])

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 4.25))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
y = 0.975
ax.text(0.0, y, "(a) characters", fontsize=9.5, color=lm.INK, va="top", fontweight="bold")
y -= 0.075
lab = {0: "uniform", 1: "$n=1$", 2: "$n=2$", 3: "$n=3$", 4: "$n=4$", 6: "$n=6$"}
for n, s in cs:
    ax.text(0.0, y, lab[n], fontsize=8.5, color=lm.ACCENT, va="top")
    ax.text(0.115, y, s.upper(), fontsize=7.6, family="monospace", color=lm.INK, va="top")
    y -= 0.058
y -= 0.03
ax.text(0.0, y, "(b) words", fontsize=9.5, color=lm.INK, va="top", fontweight="bold")
y -= 0.075
fig.canvas.draw()
rend = fig.canvas.get_renderer()
W = fig.get_figwidth() * fig.dpi
for n, s in ws:
    L, i0 = longest_copy(s)
    hi = set(range(i0, i0 + L)) if L >= 8 else set()
    ax.text(0.0, y, f"$n={n}$", fontsize=8.5, color=lm.ACCENT, va="top")
    x = 0.115
    for i, w in enumerate(s):
        if w == ".":
            continue
        txt = w + ("." if i + 1 < len(s) and s[i + 1] == "." else "")
        t = ax.text(x, y, txt, fontsize=8.6, style="italic", va="top",
                    color=lm.CORAL if i in hi else lm.INK)
        wpx = t.get_window_extent(renderer=rend).width / W
        if x + wpx > 0.995:
            t.remove()
            y -= 0.052
            x = 0.115
            t = ax.text(x, y, txt, fontsize=8.6, style="italic", va="top",
                        color=lm.CORAL if i in hi else lm.INK)
        x += wpx + 0.0055
    y -= 0.074
lm.save(fig, __file__, "ch02_samples")
