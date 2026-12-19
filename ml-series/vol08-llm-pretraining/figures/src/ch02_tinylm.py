"""Chapter 2: a tiny language model, pretrained for real, in NumPy.

One honest training run feeds three figures:
  ch02_training_curve  loss (nats/token) vs tokens processed; reference lines
                       for the uniform guess (ln V), unigram and bigram counts.
  ch02_prequential     the first pass over the data as a compressor: per-batch
                       cost of each *unseen* batch before the model trains on it
                       (area = code length), and the resulting file size next to
                       zlib, lzma and bzip2 on the same bytes.
  ch02_surprisal       where the bits go: each token of a held-out sentence
                       coloured by its surprisal under bigram counts and under
                       the trained model.

Data: the frozen snapshot of this series' own prose used in Chapter 1
(ch01_corpus.txt.gz), tokenized with the Chapter 1 byte-level BPE (1000
merges, V = 1256). Model: a Bengio-style MLP language model that reads the
previous K = 4 tokens (embedding 48, tanh hidden layer 256), trained with Adam.
It stands in for web text and a Transformer; it is small enough to train in
well under a minute on one CPU core.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib, zlib, lzma, bz2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import lmstyle as lm
from ch01_bpelib import BPE, load_corpus

lm.setup(accent="4A235A")
A = lm.ACCENT

# ------------------------------------------------------------------ data
text = load_corpus()
bpe = BPE().train(text, 1000)
V = 256 + 1000
ids = np.array(bpe.encode(text))
cut = int(0.9 * len(ids))
tr, te = ids[:cut], ids[cut:]
train_bytes = sum(len(bpe.vocab[i]) for i in tr)

# ------------------------------------------------------------------ model
K, d, H, B, lr = 4, 48, 256, 128, 3e-3
rng = np.random.default_rng(0)
f32 = np.float32
E = rng.normal(0, 0.1, (V, d)).astype(f32)
W1 = rng.normal(0, 1 / np.sqrt(K * d), (K * d, H)).astype(f32)
b1 = np.zeros(H, f32)
W2 = np.zeros((H, V), f32)          # zero output layer: step-0 prediction is uniform
b2 = np.zeros(V, f32)
P = [E, W1, b1, W2, b2]
M1 = [np.zeros_like(p) for p in P]
M2 = [np.zeros_like(p) for p in P]


def contexts(seq, pos):
    return np.stack([seq[pos - K + j] for j in range(K)], 1)


def forward(X):
    e = E[X].reshape(len(X), -1)
    h = np.tanh(e @ W1 + b1)
    z = h @ W2 + b2
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return e, h, p


def nll(seq, pos):
    _, _, p = forward(contexts(seq, pos))
    return -np.log(p[np.arange(len(pos)), seq[pos]])


te_pos = np.arange(K, len(te))
te_sub = te_pos[::4]
step, seen = 0, 0
total_steps = 2 * ((cut - K) // B)
preq, train_curve, val_curve = [], [], [(0, float(nll(te, te_sub).mean()))]
for epoch in range(2):
    pos_all = np.arange(K, cut)
    order = pos_all if epoch == 0 else rng.permutation(pos_all)
    for s in range(0, len(order) - B + 1, B):
        pos = order[s:s + B]
        X, y = contexts(tr, pos), tr[pos]
        e, h, p = forward(X)
        loss = -np.log(p[np.arange(B), y])
        if epoch == 0:                   # cost of this batch BEFORE learning from it
            preq.append(loss.sum())
        seen += B
        train_curve.append((seen, loss.mean()))
        g = p
        g[np.arange(B), y] -= 1
        g /= B
        gW2, gb2 = h.T @ g, g.sum(0)
        ga = (g @ W2.T) * (1 - h ** 2)
        gW1, gb1 = e.T @ ga, ga.sum(0)
        gE = np.zeros_like(E)
        np.add.at(gE, X, (ga @ W1.T).reshape(B, K, d))
        step += 1
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * step / total_steps))   # cosine schedule
        for i, (pp, gg) in enumerate(zip(P, [gE, gW1, gb1, gW2, gb2])):
            M1[i] = 0.9 * M1[i] + 0.1 * gg
            M2[i] = 0.999 * M2[i] + 0.001 * gg * gg
            pp -= lr_t * (M1[i] / (1 - 0.9 ** step)) / (np.sqrt(M2[i] / (1 - 0.999 ** step)) + 1e-8)
        if step % 150 == 0:
            val_curve.append((seen, float(nll(te, te_sub).mean())))
val_curve.append((seen, float(nll(te, te_pos).mean())))
n_params = sum(p.size for p in P)
print("val curve", [(a, round(b, 3)) for a, b in val_curve[::4]])

# ------------------------------------------------------------------ baselines
uni = np.bincount(tr, minlength=V) + 1.0
uni /= uni.sum()
uni_val = -np.log(uni[te]).mean()
alpha = 0.05
big = np.full((V, V), alpha)
np.add.at(big, (tr[:-1], tr[1:]), 1)
big /= big.sum(1, keepdims=True)
big_val = -np.log(big[te[:-1], te[1:]]).mean()

raw = b"".join(bpe.vocab[i] for i in tr)
sizes = {
    "raw UTF-8": len(raw),
    "uniform over tokens": len(tr) * np.log2(V) / 8,
    "zlib": len(zlib.compress(raw, 9)),
    "lzma": len(lzma.compress(raw, preset=9)),
    "bzip2": len(bz2.compress(raw, 9)),
    "tiny LM (prequential)": np.sum(preq) / np.log(2) / 8,
}
print("V", V, "params", n_params, "train tokens", len(tr), "train bytes", train_bytes)
print("step0 loss", train_curve[0][1], "lnV", np.log(V))
print("final val nats", val_curve[-1][1], "unigram", uni_val, "bigram", big_val)
print("bits/byte val", val_curve[-1][1] / np.log(2) * len(te) / sum(len(bpe.vocab[i]) for i in te))
for k, v in sizes.items():
    print(f"{k:32s} {v/1000:8.1f} kB  {8*v/len(raw):.2f} bits/byte")

# ------------------------------------------------------------------ fig 1: training curve
fig, ax = lm.figure("text", aspect=0.56)
tc = np.array(train_curve)
w = 25
sm = np.convolve(tc[:, 1], np.ones(w) / w, mode="valid")
ax.plot(tc[:, 0] / 1e3, tc[:, 1], color=A, alpha=0.13, lw=0.6)
ax.plot(tc[w - 1:, 0] / 1e3, sm, color=A, lw=1.4)
vc = np.array(val_curve)
ax.plot(vc[:, 0] / 1e3, vc[:, 1], color=lm.CORAL, lw=1.4)
xmax = tc[-1, 0] / 1e3
for yv, lab, col in [(np.log(V), r"uniform guess: $\ln V = \ln 1256 \approx 7.14$", lm.GRAY),
                     (uni_val, f"unigram counts: {uni_val:.2f}", lm.GRAY),
                     (big_val, f"bigram counts: {big_val:.2f}", lm.GRAY)]:
    ax.axhline(yv, color=col, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(xmax * 0.995, yv + 0.06, lab, ha="right", va="bottom", fontsize=7.5, color="#555555")
ax.text(xmax * 0.80, 3.18, "training batches (smoothed)", color=A, fontsize=7.5, ha="center")
lm.annotate(ax, "held-out text\n(never trained on)", xy=(118, vc[np.argmin(np.abs(vc[:, 0] / 1e3 - 118)), 1] + 0.03),
            xytext=(78, 5.5), color=lm.CORAL)
ax.axvline(len(tr) / 1e3, color="#BBBBBB", lw=0.6, zorder=0)
ax.text(len(tr) / 1e3 + 6, 5.75, "second pass\nbegins", fontsize=7, color="#777777", va="top")
lm.annotate(ax, "step 0: loss is\nexactly $\\ln V$", xy=(2, np.log(V) - 0.02), xytext=(40, 6.5))
ax.set_xlim(0, xmax)
ax.set_ylim(2.6, 7.65)
ax.set_xlabel("tokens processed (thousands)")
ax.set_ylabel("loss (nats per token)")
lm.save(fig, __file__, "ch02_training_curve")

# ------------------------------------------------------------------ fig 2: prequential code
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                              gridspec_kw=dict(width_ratios=[1.0, 1], wspace=0.08))
bits = np.array(preq) / np.log(2) / B          # bits per token, each batch before training on it
x = (np.arange(len(bits)) + 1) * B / 1e3
kern = 9
bs = np.array([bits[max(0, i - kern // 2):i + kern // 2 + 1].mean() for i in range(len(bits))])
ax.fill_between(x, 0, bs, color=A, alpha=0.22, lw=0)
ax.plot(x, bs, color=A, lw=1.2)
ax.axhline(np.log2(V), color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(x[-1], np.log2(V) + 0.25, r"uniform: $\log_2 V \approx 10.3$ bits", ha="right", fontsize=7, color="#555555")
ax.text(x[-1] * 0.5, 2.4, "shaded area\n= total bits\nto send the\nwhole text", ha="center",
        fontsize=7.5, color=A)
ax.set_xlim(0, x[-1])
ax.set_ylim(0, 11.6)
ax.set_xlabel("tokens seen so far (thousands)")
ax.set_ylabel("bits per new token")
ax.set_title("(a) cost of each unseen batch", fontsize=8.5, loc="left")

names = list(sizes.keys())
vals = np.array([sizes[k] for k in names]) / 1e3
cols = [lm.GRAY, lm.GRAY, lm.BLUE, lm.BLUE, lm.BLUE, A]
yy = np.arange(len(names))[::-1]
ax2.barh(yy, vals, color=cols, height=0.62, alpha=0.9)
for yi, v, n in zip(yy, vals, names):
    ax2.text(v + 12, yi, f"{v:.0f} kB", va="center", fontsize=7, color=lm.INK)
    ax2.text(-12, yi, n, va="center", ha="right", fontsize=7, color=lm.INK)
ax2.set_xlim(0, 1080)
ax2.set_yticks([])
ax2.spines["left"].set_visible(False)
ax2.set_xlabel("size (kB)")
ax2.set_title("(b) the same text, compressed", fontsize=8.5, loc="right")
pos = ax2.get_position()
ax2.set_position([pos.x0 + 0.13, pos.y0, pos.width - 0.13, pos.height])
lm.save(fig, __file__, "ch02_prequential")

# ------------------------------------------------------------------ fig 3: surprisal strips
sentence = " Now flip the coin a sixth time, and suppose it lands tails."
full = bpe.encode(text)
# find the sentence in the held-out token stream so the model sees its real left context
txt_te = b"".join(bpe.vocab[i] for i in te).decode("utf-8")
assert sentence in txt_te
# token index where the sentence starts
acc, start = 0, None
byte_off = len(txt_te[:txt_te.index(sentence)].encode())
for j, t in enumerate(te):
    if acc == byte_off:
        start = j
        break
    acc += len(bpe.vocab[t])
toks = bpe.encode(sentence)
assert list(te[start:start + len(toks)]) == toks
pos = np.arange(start, start + len(toks))
s_lm = nll(te, pos) / np.log(2)
s_bg = -np.log2(big[te[pos - 1], te[pos]])
labels = [bpe.vocab[t].decode().replace(" ", "\u2423") for t in toks]
print("sentence bits: bigram", s_bg.sum(), "LM", s_lm.sum(), "tokens", len(toks))
for l, a_, b_ in zip(labels, s_bg, s_lm):
    print(f"  {l:10s} {a_:5.1f} {b_:5.1f}")

cm = LinearSegmentedColormap.from_list("surp", ["#FBFAFD", "#D9CCE6", "#9B6FB8", A])
norm = Normalize(0, 12)
FW = lm.WIDTHS["wide"]
fig = plt.figure(figsize=(FW, 1.8))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW)
ax.set_ylim(0, 1.8)
ax.axis("off")
charw, pad, gap, h, minw = 0.056, 0.028, 0.018, 0.27, 0.23


def strip(y, vals, title):
    xx = 0.02
    ax.text(xx, y + 0.2, title, fontsize=8, color=lm.INK, va="bottom")
    for lab, b in zip(labels, vals):
        wdt = max(minw, charw * len(lab) + 2 * pad)
        ax.add_patch(FancyBboxPatch((xx, y - h / 2), wdt, h,
                                    boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=cm(norm(b)), ec="#CFC6D8", lw=0.4))
        ax.text(xx + wdt / 2, y + 0.005, lab, ha="center", va="center", fontsize=7,
                family="DejaVu Sans Mono", color="white" if b > 7.5 else lm.INK)
        ax.text(xx + wdt / 2, y - h / 2 - 0.03, f"{b:.1f}", ha="center", va="top",
                fontsize=7, color="#666666")
        xx += wdt + gap
    return xx


strip(1.27, s_bg, f"(a) bigram counts: {s_bg.sum():.0f} bits in total")
strip(0.45, s_lm, f"(b) tiny neural LM, 4 tokens of context: {s_lm.sum():.0f} bits in total")
cax = fig.add_axes([0.83, 0.86, 0.15, 0.04])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
cb.set_ticks([0, 6, 12])
cb.ax.tick_params(labelsize=7, length=2)
cb.outline.set_linewidth(0.4)
cax.set_title("surprisal (bits)", fontsize=7, pad=2)
lm.save(fig, __file__, "ch02_surprisal")
