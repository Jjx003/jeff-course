"""Chapter 7: compression is prediction.
Figures:
  ch07_arith  - arithmetic coding of the message "a c b" under a model with
                P(a)=0.6, P(b)=0.3, P(c)=0.1: each symbol zooms into its
                slice; the final interval's width is the message probability.
  ch07_ngram  - bits per character of character n-gram models (add-alpha
                smoothing), trained on the text of Chapters 1-5 of this
                volume and tested on Chapter 6, compared with zlib.
                The text is the LaTeX source with commands and maths
                stripped, lower-cased, letters and spaces only."""
import sys, pathlib, re, zlib, math
from collections import Counter, defaultdict
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
CH = pathlib.Path(__file__).resolve().parents[2] / "chapters"


def fig_arith():
    P = {"a": 0.6, "b": 0.3, "c": 0.1}
    cols = {"a": lm.BLUE, "b": lm.GOLD, "c": lm.CORAL}
    msg = "acb"
    lo, hi = 0.0, 1.0
    levels = []
    for s in msg:
        levels.append((lo, hi, s))
        w = hi - lo
        cum = 0.0
        for t in "abc":
            if t == s:
                lo, hi = lo + cum * w, lo + (cum + P[t]) * w
                break
            cum += P[t]
    levels.append((lo, hi, None))
    # shortest binary fraction whose dyadic interval lies inside [lo, hi)
    k = 1
    while True:
        m = math.ceil(lo * 2 ** k)
        if (m + 1) / 2 ** k <= hi:
            break
        k += 1
    code = format(m, "b").zfill(k)
    print("final", lo, hi, hi - lo, -math.log2(hi - lo), "code", code, k, m / 2 ** k)
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 2.55))
    H = 0.42
    gap = 0.62
    ys = [3 * gap, 2 * gap, gap, 0]
    for i, (l, h, s) in enumerate(levels):
        y = ys[i]
        w = h - l
        if s is not None:
            cum = 0.0
            for t in "abc":
                x0 = cum; x1 = cum + P[t]
                ax.add_patch(Rectangle((x0, y), P[t], H, fc=cols[t], ec="white", lw=1.2,
                                       alpha=1.0 if t == s else 0.35))
                lab = t if P[t] * 1 > 0.05 else t
                ax.text((x0 + x1) / 2, y + H / 2, t, ha="center", va="center", fontsize=8.5,
                        color="white" if t == s else "#333333", weight="bold" if t == s else None)
                cum += P[t]
            ax.text(-0.02, y + H / 2, f"[{l:.3f}, {h:.3f})" if i else "[0, 1)", ha="right", va="center",
                    fontsize=7.5, color="#444444")
            ax.text(1.02, y + H / 2, (f"read '{s}': keep its slice" if i == 0 else f"read '{s}'"),
                    ha="left", va="center", fontsize=7.5, color="#444444")
            # zoom polygon to next level
            cum = 0.0
            for t in "abc":
                if t == s:
                    break
                cum += P[t]
            poly = Polygon([[cum, y], [cum + P[s], y], [1, ys[i + 1] + H], [0, ys[i + 1] + H]],
                           closed=True, fc=cols[s], alpha=0.16, ec="none")
            ax.add_patch(poly)
        else:
            ax.add_patch(Rectangle((0, y), 1, H, fc=A, ec="white", alpha=0.85))
            ax.text(0.5, y + H / 2, r"message 'acb': width $0.6\times0.1\times0.3 = 0.018$",
                    ha="center", va="center", fontsize=7.8, color="white")
            ax.text(-0.02, y + H / 2, f"[{l:.3f}, {h:.3f})", ha="right", va="center", fontsize=7.5,
                    color="#444444")
            ax.text(1.02, y + H / 2 + 0.09, f"$\\log_2(1/0.018) = {-math.log2(h - l):.1f}$ bits", ha="left",
                    va="center", fontsize=7.5, color=A)
            ax.text(1.02, y + H / 2 - 0.11, f"code: {code} ({k} bits)", ha="left", va="center",
                    fontsize=7.5, color=A)
    ax.set_xlim(-0.33, 1.42); ax.set_ylim(-0.08, 3 * gap + H + 0.05)
    ax.axis("off")
    lm.save(fig, __file__, "ch07_arith")


def clean(text):
    text = re.sub(r"(?<!\\)%.*", " ", text)
    for env in ["equation", "equation\\*", "align", "align\\*", "tikzpicture", "lstlisting", "figure",
                "widefigure", "tabular", "gather", "multline"]:
        text = re.sub(r"\\begin\{" + env + r"\}.*?\\end\{" + env + r"\}", " ", text, flags=re.S)
    text = re.sub(r"\\\[.*?\\\]", " ", text, flags=re.S)
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\\(ref|label|eqref|cite|includegraphics|seevol)\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z]+", " ", text)
    return re.sub(r" +", " ", text).strip()


def ngram_bits(train, test, n, alpha=0.02):
    V = 27
    if n == 0:
        return math.log2(V), math.log2(V)
    ctx = defaultdict(Counter)
    pad = " " * (n - 1)
    tr = pad + train
    for i in range(n - 1, len(tr)):
        ctx[tr[i - n + 1:i]][tr[i]] += 1
    tot = {c: sum(v.values()) for c, v in ctx.items()}

    def bits(s):
        s = pad + s
        b = 0.0
        for i in range(n - 1, len(s)):
            c = s[i - n + 1:i]
            cnt = ctx[c][s[i]] if c in ctx else 0
            t = tot.get(c, 0)
            b -= math.log2((cnt + alpha) / (t + alpha * V))
        return b / (len(s) - (n - 1))
    return bits(train), bits(test)


def fig_ngram():
    train = " ".join(clean((CH / f"ch0{i}.tex").read_text()) for i in range(1, 6))
    test = clean((CH / "ch06.tex").read_text())
    print("chars train", len(train), "test", len(test))
    ns = list(range(0, 9))
    res = [ngram_bits(train, test, n) for n in ns]
    tr = np.array([r[0] for r in res]); te = np.array([r[1] for r in res])
    z = 8 * len(zlib.compress(test.encode(), 9)) / len(test)
    print("train", np.round(tr, 3)); print("test", np.round(te, 3)); print("zlib", z)
    fig, ax = lm.figure("text", aspect=0.5)
    ax.plot(ns, te, color=A, marker="o", ms=4.5, mec="white", mew=0.6, lw=1.8)
    ax.plot(ns, tr, color=lm.GRAY, marker="o", ms=3.5, mec="white", mew=0.5, lw=1.0, ls=(0, (3, 2)))
    ax.axhline(z, color=lm.CORAL, lw=1.0)
    ax.text(8.35, z - 0.12, "zlib, a\ngeneral-purpose\ncompressor", color=lm.CORAL, fontsize=7.5, va="top")
    best = int(np.argmin(te))
    lm.annotate(ax, "uniform guess:\n$\\log_2 27 = 4.75$ bits", xy=(0, te[0]), xytext=(1.0, 4.5))
    lm.annotate(ax, f"letter frequencies only:\n{te[1]:.2f} bits", xy=(1, te[1]), xytext=(2.0, 3.75))
    lm.annotate(ax, f"best: {te[best]:.2f} bits\n(previous {best - 1} letters)", xy=(best, te[best]),
                xytext=(1.9, 0.75), color=A)
    ax.text(6.3, 0.55, "on the training text", color=lm.GRAY, fontsize=7.5)
    ax.text(5.35, 1.55, "on unseen text", color=A, fontsize=7.5)
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, 5.0)
    ax.set_xticks(ns)
    ax.set_xticklabels(["unif."] + [str(n - 1) for n in ns[1:]])
    ax.set_xlabel("letters of context the model looks back at")
    ax.set_ylabel("bits per character")
    ax.spines["bottom"].set_bounds(0, 8)
    lm.save(fig, __file__, "ch07_ngram")


if __name__ == "__main__":
    fig_arith()
    fig_ngram()
