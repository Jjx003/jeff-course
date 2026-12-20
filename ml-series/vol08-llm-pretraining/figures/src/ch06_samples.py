"""Chapter 6, opening figure: one model, one prompt, five decoders.

The model is the Newton toy language model of ch06_toylm.py (Kneser-Ney
trigram + copy cache, trained on 90% of *Opticks*).  Each row continues the
same prompt for 40 tokens with a different decoding rule; one sample per
row, seed fixed.  Every word is shaded by its surprisal -log2 p under the
model (the unmodified model distribution, whatever rule chose the word).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import lmstyle as lm
from ch06_toylm import ToyLM, generate, beam_search, apply_temperature, top_p, PUNCT

lm.setup(accent="4A235A")
A = lm.ACCENT
model = ToyLM()
prompt = "when the light of the sun falls upon the prism".split()
pid = model.encode(prompt)
N_NEW = 40

rows = [
    ("greedy", "argmax at every step", lambda: generate(model, pid, N_NEW, lambda p: apply_temperature(p, 0), None)),
    ("beam search", "width 4", lambda: beam_search(model, pid, N_NEW, 4)),
    ("pure sampling", r"$\tau = 1$", lambda: generate(model, pid, N_NEW, lambda p: p, np.random.default_rng(3))),
    ("hot sampling", r"$\tau = 1.6$", lambda: generate(model, pid, N_NEW, lambda p: apply_temperature(p, 1.6), np.random.default_rng(3))),
    ("nucleus sampling", r"top-$p$, $p = 0.9$", lambda: generate(model, pid, N_NEW, lambda p: top_p(p, 0.9), np.random.default_rng(3))),
]

cm = LinearSegmentedColormap.from_list("surp", ["#FFFFFF", "#EADFF0", "#C9A9D6", A])
norm = Normalize(0, 14)

FW = lm.WIDTHS["wide"]
LEFT = 1.18          # inches reserved for row labels
LINE_H = 0.215
fig = plt.figure(figsize=(FW, 5.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW)
ax.set_ylim(0, 4.0)
ax.axis("off")
renderer = fig.canvas.get_renderer()


def width_in(txt):
    t = ax.text(0, 0, txt, fontsize=7.6)
    w = t.get_window_extent(renderer).width / fig.dpi
    t.remove()
    return w


def words_of(ids):
    """display words for generated ids, with surprisal of each token"""
    lp = model.logprobs(ids, len(pid))
    toks = [model.vocab[i] for i in ids[len(pid):]]
    out = [[prompt[-1], [None]]]   # placeholder so punctuation can attach
    cap = prompt[-1] == "."
    for t, s in zip(toks, -lp / np.log(2)):
        if t in PUNCT:
            out[-1][0] += t
            if out[-1][1][0] is not None:
                out[-1][1].append(s)
            cap = t == "."
            continue
        disp = t.capitalize() if (cap or t == "i") else t
        out.append([disp, [s]])
        cap = False
    return out, -lp.mean() / np.log(2)


# ---- first pass: lay out every row, to know the figure height ---------
laid = []
for name, sub, fn in rows:
    ids = fn()
    words, mean_bits = words_of(ids)
    lines, x, cur = [], LEFT, []
    for disp, ss in words:
        w = width_in(disp)
        if x + w > FW - 0.05:
            lines.append(cur); cur = []; x = LEFT
        cur.append((x, w, disp, ss))
        x += w + 0.045
    lines.append(cur)
    laid.append((name, sub, mean_bits, lines))
    print(name, f"{mean_bits:.2f}", model.decode(ids[len(pid):]))

row_h = [max(len(L) * LINE_H, 0.50) + 0.17 for *_, L in laid]
H = 0.45 + sum(row_h)
fig.set_size_inches(FW, H)
ax.set_ylim(0, H)

y = H - 0.14
ax.text(0.02, y, "Prompt:", fontsize=7.8, color=lm.INK, weight="bold", va="center")
ax.text(LEFT, y, "When the light of the sun falls upon the prism \u2026", fontsize=7.8,
        color=lm.INK, va="center", style="italic")
y -= 0.36
for (name, sub, mean_bits, lines), rh in zip(laid, row_h):
    ax.text(0.02, y, name, fontsize=7.8, color=A, weight="bold", va="center")
    ax.text(0.02, y - 0.13, sub, fontsize=7, color="#555555", va="top")
    ax.text(0.02, y - 0.30, f"{mean_bits:.1f} bits/word", fontsize=7, color="#555555", va="top")
    yy = y
    for line in lines:
        for x, w, disp, ss in line:
            if ss[0] is None:       # the last prompt word, for context
                ax.text(x, yy, disp, fontsize=7.6, va="center", color="#999999", style="italic")
                continue
            s = max(ss)
            ax.add_patch(FancyBboxPatch((x - 0.012, yy - 0.075), w + 0.024, 0.15,
                                        boxstyle="round,pad=0,rounding_size=0.025",
                                        fc=cm(norm(s)), ec="none"))
            ax.text(x, yy, disp, fontsize=7.6, va="center",
                    color="white" if s > 9.5 else lm.INK)
        yy -= LINE_H
    y -= rh

cax = fig.add_axes([0.73, 1 - 0.30 / H, 0.22, 0.10 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
cb.set_ticks([0, 7, 14])
cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
cb.outline.set_linewidth(0.4)
cax.set_title("surprisal (bits)", fontsize=7, pad=2)
lm.save(fig, __file__, "ch06_samples")
