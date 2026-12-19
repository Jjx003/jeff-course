"""Chapter 1: tokenizer quirks, measured on our small English-trained BPE.
Figures:
  ch01_numbers      - (a) a few numbers cut by our BPE vs. split into digits;
                      (b) number of tokens for every integer 1000-9999.
  ch01_multilingual - the same short greeting in eleven languages: characters,
                      UTF-8 bytes, and tokens under our English-trained BPE.
Tokenizer: 4,000 merges trained on the frozen English corpus (ch01_bpelib.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import lmstyle as lm
from ch01_bpelib import BPE, load_corpus, show, draw_chips

lm.setup(accent="4A235A")
A = lm.ACCENT

text = load_corpus()
bpe = BPE().train(text, 4000)


def fig_numbers():
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.25))
    ax = fig.add_axes([0.0, 0.0, 0.53, 1.0])
    W, H = 0.53 * lm.WIDTHS["text"], 2.25
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    nums = [1999, 2000, 2024, 1066, 1234]
    ax.text(0.05, H - 0.12, "(a) our BPE", fontsize=8.5, va="top", color=lm.INK)
    ax.text(1.38, H - 0.12, "digits", fontsize=8.5, va="top", color=lm.INK)
    for i, n in enumerate(nums):
        y = H - 0.52 - i * 0.36
        labs = [show(b).replace("\u2423", "") for b in bpe.pieces(f" {n}")]
        draw_chips(ax, 0.05, y, labs, h=0.22, charw=0.075, pad=0.03, gap=0.03, fontsize=7.4,
                   colors=["#EEEAF2", "#F8F0DC"], edges=[A, lm.GOLD])
        draw_chips(ax, 1.38, y, list(str(n)), h=0.22, charw=0.075, pad=0.03, gap=0.03,
                   fontsize=7.4, colors=["#E7F3EA"], edges=[lm.GREEN])
        print(n, labs)
    ax2 = fig.add_axes([0.60, 0.15, 0.27, 0.66])
    grid = np.zeros((90, 100))
    for n in range(1000, 10000):
        grid[n // 100 - 10, n % 100] = len(bpe.encode(f" {n}"))
    cm = ListedColormap(["#E1A729", "#B89FC4", "#4A235A"])
    ax2.imshow(grid, cmap=cm, vmin=1.5, vmax=4.5, aspect="auto", interpolation="nearest",
               extent=(-0.5, 99.5, 99.5, 9.5))
    ax2.set_xticks([0, 50, 99]); ax2.set_xticklabels(["00", "50", "99"])
    ax2.set_yticks([10, 50, 99]); ax2.set_yticklabels(["10", "50", "99"])
    ax2.set_xlabel("last two digits", labelpad=1, fontsize=7.5)
    ax2.set_ylabel("first two digits", labelpad=1, fontsize=7.5)
    ax2.tick_params(labelsize=7)
    ax2.set_title("(b) tokens per number,\n1000\u20139999", fontsize=8.5, loc="left")
    for v, col, yy in [(2, "#E1A729", 30), (3, "#B89FC4", 50), (4, "#4A235A", 70)]:
        ax2.add_patch(plt.Rectangle((106, yy - 4), 9, 8, color=col, clip_on=False))
        ax2.text(118, yy, f"{v} tokens", fontsize=7.2, va="center", clip_on=False)
    ax2.set_ylim(99.5, 9.5)
    counts = {v: int((grid == v).sum()) for v in (2, 3, 4)}
    print("token-count histogram", counts)
    lm.save(fig, __file__, "ch01_numbers")


GREET = [("English", "Hello, how are you?"),
         ("German", "Hallo, wie geht es dir?"),
         ("French", "Bonjour, comment allez-vous ?"),
         ("Spanish", "Hola, \u00bfc\u00f3mo est\u00e1s?"),
         ("Russian", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043a\u0430\u043a \u0434\u0435\u043b\u0430?"),
         ("Greek", "\u0393\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5, \u03c4\u03b9 \u03ba\u03ac\u03bd\u03b5\u03b9\u03c2;"),
         ("Arabic", "\u0645\u0631\u062d\u0628\u0627\u060c \u0643\u064a\u0641 \u062d\u0627\u0644\u0643\u061f"),
         ("Hindi", "\u0928\u092e\u0938\u094d\u0924\u0947, \u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?"),
         ("Chinese", "\u4f60\u597d\uff0c\u4f60\u597d\u5417\uff1f"),
         ("Japanese", "\u3053\u3093\u306b\u3061\u306f\u3001\u304a\u5143\u6c17\u3067\u3059\u304b\uff1f"),
         ("Korean", "\uc548\ub155\ud558\uc138\uc694, \uc5b4\ub5bb\uac8c \uc9c0\ub0b4\uc138\uc694?")]


def fig_multilingual():
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 2.6))
    names = [g[0] for g in GREET]
    ch = np.array([len(s) for _, s in GREET])
    by = np.array([len(s.encode("utf-8")) for _, s in GREET])
    tk = np.array([len(bpe.encode(s)) for _, s in GREET])
    y = np.arange(len(GREET))[::-1]
    h = 0.26
    ax.barh(y + h, ch, height=h, color="#D9D2E0", label="characters")
    ax.barh(y, by, height=h, color="#B89FC4", label="UTF-8 bytes")
    ax.barh(y - h, tk, height=h, color=A, label="tokens (our BPE)")
    for yy, t in zip(y, tk):
        ax.text(t + 0.6, yy - h, str(t), va="center", fontsize=7, color=A)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("count for one short greeting", labelpad=1)
    ax.legend(loc="upper right", fontsize=7.5, handlelength=1.2)
    ax.set_xlim(0, 55)
    for (n, s), c, b, t in zip(GREET, ch, by, tk):
        print(f"{n:9s} chars={c:3d} bytes={b:3d} tokens={t:3d}  {s}")
    lm.save(fig, __file__, "ch01_multilingual")


fig_numbers()
fig_multilingual()
