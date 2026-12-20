"""Chapter 6: why the most probable text is degenerate (Newton toy model).

(a) Per-token probability of a held-out human continuation of a passage
    versus the beam-search (width 4) continuation of the same passage.
(b) The repetition trap: one held-out sentence repeated eight times in a row;
    probability the model assigns to each of its tokens, for the full model
    (trigram + copy cache) and for the trigram alone.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_toylm import ToyLM, beam_search

lm.setup(accent="4A235A")
A = lm.ACCENT
model = ToyLM()
H = list(model.heldout)
voc = model.vocab

# ---------------- (a) human vs beam --------------------------------------
dots = [i for i in range(len(H)) if voc[H[i]] == "."]
start = None
for d in dots:
    seg = H[d - 40:d + 1 + 50]
    if d > 40 and model.unk not in seg:
        start = d + 1
        break
prompt = H[start - 40:start]
human = H[start:start + 50]
beam = beam_search(model, prompt, 50, 4)[len(prompt):]
p_h = np.exp(model.logprobs(prompt + human, len(prompt)))
p_b = np.exp(model.logprobs(prompt + beam, len(prompt)))
print("prompt:", model.decode(prompt))
print("human :", model.decode(human), p_h.mean())
print("beam  :", model.decode(beam), p_b.mean())

# ---------------- (b) repetition trap ------------------------------------
sent = None
for a, b in zip(dots, dots[1:]):
    s = H[a + 1:b + 1]
    if 11 <= len(s) <= 14 and model.unk not in s and a > 30:
        sent, ctx = s, H[a - 30:a + 1]
        break
print("sentence:", model.decode(sent))
R = 8
seq = ctx + sent * R
p_full = np.exp(model.logprobs(seq, len(ctx)))
kap = model.kappa
model.kappa = None
p_tri = np.exp(model.logprobs(seq, len(ctx)))
model.kappa = kap
L = len(sent)
for r in range(R):
    print("rep", r + 1, p_full[r * L:(r + 1) * L].mean().round(3), p_tri[r * L:(r + 1) * L].mean().round(3))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], wspace=0.26, hspace=0.18)
t = np.arange(1, 51)
for row, (pp, col, lab) in enumerate([(p_b, lm.CORAL, "beam search, width 4"),
                                      (p_h, A, "what Newton actually wrote")]):
    ax = fig.add_subplot(gs[row, 0])
    ax.vlines(t, 0, pp, color=col, lw=1.0, alpha=0.85)
    ax.plot(t, pp, "o", color=col, ms=2.0)
    ax.axhline(pp.mean(), color=col, lw=0.8, ls="--")
    ax.text(1, 1.08, f"{lab}: mean {pp.mean():.2f}", color=col, fontsize=7.4, va="top",
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.set_xlim(0, 51)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1])
    if row == 0:
        ax.set_xticklabels([])
        ax.set_title("(a) human text is full of surprises", fontsize=8.5, loc="left")
    else:
        ax.set_xlabel("position in the continuation", labelpad=1)
fig.text(0.065, 0.53, "probability of each token", rotation=90, va="center", ha="center", fontsize=8.5)
axs = [None, fig.add_subplot(gs[:, 1])]

ax = axs[1]
x = np.arange(len(seq) - len(ctx))
for r in range(R):
    if r % 2 == 0:
        ax.axvspan(r * L - 0.5, (r + 1) * L - 0.5, color=A, alpha=0.05, lw=0)
    ax.text((r + 0.5) * L, 0.83, f"{r + 1}", ha="center", fontsize=7, color="#666666")
ax.text(-1, 0.83, "copy", ha="right", fontsize=7, color="#666666")
ax.plot(x, p_tri, color=lm.GRAY, lw=0.9, ls="--")
ax.plot(x, p_full, color=A, lw=1.2, marker="o", ms=2)
for r in range(R):
    m = p_full[r * L:(r + 1) * L].mean()
    ax.plot([r * L - 0.3, (r + 1) * L - 0.7], [m, m], color=lm.CORAL, lw=1.4)
lm.annotate(ax, "mean over each copy", (5.5 * L, p_full[5 * L:6 * L].mean()), (2.0 * L, 0.55), color=lm.CORAL)
ax.text(R * L - 0.5, 0.74, "dashed: trigram alone (no copying)", color=lm.GRAY, fontsize=7, ha="right")
ax.set_xlim(-0.5, R * L - 0.5)
ax.set_ylim(0, 0.8)
ax.set_xticks([])
ax.set_xlabel("one held-out sentence, repeated eight times", labelpad=3)
ax.set_title("(b) every repetition makes the next more likely", fontsize=8.5, loc="left", pad=15)
lm.save(fig, __file__, "ch06_degeneration")
