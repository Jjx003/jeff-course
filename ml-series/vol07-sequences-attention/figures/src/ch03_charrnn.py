"""Chapter 3: a character-level RNN language model trained on Newton's *Opticks*.

Trains a vanilla (Elman) RNN with NumPy -- the exact model of Section 3.5 --
then produces four figures from the one trained model:

  ch03_training.pdf   validation bits/char during training vs. n-gram baselines
  ch03_samples.pdf    text sampled from the model at several points in training
  ch03_surprisal.pdf  per-character surprisal along a validation passage, and
                      mean surprisal by position inside a word
  ch03_neuron.pdf     one hidden unit's activation painted over validation text

Corpus: the same cleaned *Opticks* text as Chapter 2 (ch02_opticks.txt.gz),
reduced to Shannon's 27 symbols (a-z and space). Split: consecutive blocks of
5,000 characters, every tenth block held out for validation (about 50k chars).
Runtime: roughly a minute on one CPU core.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # tiny matrices: threads only hurt
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import gzip  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import textwrap  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ALPHA = " abcdefghijklmnopqrstuvwxyz"
V, H, B, T = 27, 128, 32, 64
STEPS, LR, CLIP = 5000, 3e-3, 1.0
SNAPSHOTS = [0, 200, 1000, 5000]


# ---------------------------------------------------------------- data
def load_text():
    with gzip.open(HERE / "ch02_opticks.txt.gz", "rt", encoding="utf-8") as f:
        t = f.read().lower().replace("'", "")
    t = re.sub(r"[^a-z]+", " ", t)
    return re.sub(r" +", " ", t).strip()


text = load_text()
data = np.array([ALPHA.index(c) for c in text], dtype=np.int64)
tr_parts, va_parts = [], []
for j, i in enumerate(range(0, len(data), 5000)):
    (va_parts if j % 10 == 9 else tr_parts).append(data[i:i + 5000])
tr, va = np.concatenate(tr_parts), np.concatenate(va_parts)
va_text = "".join(ALPHA[i] for i in va)
tr_text = "".join(ALPHA[i] for i in tr)

# ---------------------------------------------------------------- model
rng = np.random.default_rng(0)
P = {"Wxh": rng.normal(0, 0.1, (V, H)),       # row-vector convention: h = tanh(x Wxh + h Whh + b)
     "Whh": np.linalg.qr(rng.normal(size=(H, H)))[0] * 0.9,
     "bh": np.zeros(H),
     "Why": rng.normal(0, 1 / math.sqrt(H), (H, V)),
     "by": np.zeros(V)}
EYE = np.eye(V)


def step_h(x_idx, h):
    return np.tanh(P["Wxh"][x_idx] + h @ P["Whh"] + P["bh"])


def log_softmax(lo):
    lo = lo - lo.max(-1, keepdims=True)
    return lo - np.log(np.exp(lo).sum(-1, keepdims=True))


def forward_backward(X, Y, h0):
    """Truncated BPTT over one (B, T) chunk. Returns mean loss (nats), grads, last h."""
    nb, nt = X.shape
    hs = np.zeros((nb, nt + 1, H))
    hs[:, 0] = h0
    for t in range(nt):
        hs[:, t + 1] = step_h(X[:, t], hs[:, t])
    Hs = hs[:, 1:]
    p = np.exp(log_softmax(Hs @ P["Why"] + P["by"]))
    bi, ti = np.arange(nb)[:, None], np.arange(nt)[None]
    loss = -np.log(p[bi, ti, Y]).mean()
    d = p
    d[bi, ti, Y] -= 1.0                       # softmax + cross-entropy: p - onehot
    d /= nb * nt
    G = {"Why": Hs.reshape(-1, H).T @ d.reshape(-1, V), "by": d.sum((0, 1)),
         "Whh": np.zeros((H, H)), "Wxh": np.zeros((V, H)), "bh": np.zeros(H)}
    dH = d @ P["Why"].T
    dnext = np.zeros((nb, H))
    for t in reversed(range(nt)):
        da = (dH[:, t] + dnext) * (1 - hs[:, t + 1] ** 2)
        G["Whh"] += hs[:, t].T @ da
        G["Wxh"] += EYE[X[:, t]].T @ da
        G["bh"] += da.sum(0)
        dnext = da @ P["Whh"].T
    return loss, G, hs[:, -1]


def bits_per_char(seq, nstreams=16):
    L = (len(seq) - 1) // nstreams * nstreams
    X = seq[:L].reshape(nstreams, -1)
    Y = seq[1:L + 1].reshape(nstreams, -1)
    h = np.zeros((nstreams, H))
    tot = 0.0
    for t in range(X.shape[1]):
        h = step_h(X[:, t], h)
        tot += log_softmax(h @ P["Why"] + P["by"])[np.arange(nstreams), Y[:, t]].sum()
    return -tot / X.size / math.log(2)


def sample(prime, n, temp=1.0, seed=0):
    r = np.random.default_rng(seed)
    h = np.zeros(H)
    for c in prime[:-1]:
        h = step_h(ALPHA.index(c), h)
    x, out = ALPHA.index(prime[-1]), prime
    for _ in range(n):
        h = step_h(x, h)
        lp = log_softmax((h @ P["Why"] + P["by"]) / temp)
        x = r.choice(V, p=np.exp(lp))
        out += ALPHA[x]
    return out


# ---------------------------------------------------------------- n-gram baselines
def kn_bits(train_s, test_s, n, D=0.75):
    """Interpolated absolute-discounting n-gram over characters (Chapter 2's recipe)."""
    cnt = [Counter() for _ in range(n + 1)]
    for k in range(1, n + 1):
        cnt[k].update(train_s[i:i + k] for i in range(len(train_s) - k + 1))
    ctx = [Counter() for _ in range(n + 1)]
    ty = [Counter() for _ in range(n + 1)]
    for k in range(1, n + 1):
        for g, v in cnt[k].items():
            ctx[k][g[:-1]] += v
            ty[k][g[:-1]] += 1

    def p(w, h):
        if not h:
            N = ctx[1][""]
            return max(cnt[1][w] - D, 0) / N + D * ty[1][""] / N / V
        lower = p(w, h[1:])
        ch = ctx[len(h) + 1][h]
        if ch == 0:
            return lower
        return max(cnt[len(h) + 1][h + w] - D, 0) / ch + D * ty[len(h) + 1][h] / ch * lower

    s = sum(math.log2(p(test_s[i], test_s[i - n + 1:i])) for i in range(n - 1, len(test_s)))
    return -s / (len(test_s) - n + 1), len(cnt[n])


# ---------------------------------------------------------------- train
curve_steps, curve_bpc, samples = [], [], {}
L_str = (len(tr) - 1) // B
Xall, Yall = tr[:L_str * B].reshape(B, L_str), tr[1:L_str * B + 1].reshape(B, L_str)
M = {k: np.zeros_like(v) for k, v in P.items()}
S = {k: np.zeros_like(v) for k, v in P.items()}
h, pos, clipped = np.zeros((B, H)), 0, 0
for it in range(STEPS + 1):
    if it in SNAPSHOTS:
        samples[it] = sample("the ", 150, seed=it + 1)
    if it % 250 == 0:
        curve_steps.append(it)
        curve_bpc.append(bits_per_char(va))
        print(f"step {it:5d}  val bpc {curve_bpc[-1]:.3f}", flush=True)
    if it == STEPS:
        break
    if pos + T > L_str:
        pos, h = 0, np.zeros((B, H))
    loss, G, h = forward_backward(Xall[:, pos:pos + T], Yall[:, pos:pos + T], h)
    pos += T
    gn = math.sqrt(sum((g ** 2).sum() for g in G.values()))
    if gn > CLIP:
        clipped += 1
        for g in G.values():
            g *= CLIP / gn
    lr = LR * (0.1 + 0.45 * (1 + math.cos(math.pi * it / STEPS)))   # cosine decay to LR/10
    for k in P:
        M[k] = 0.9 * M[k] + 0.1 * G[k]
        S[k] = 0.999 * S[k] + 0.001 * G[k] ** 2
        P[k] -= lr * (M[k] / (1 - 0.9 ** (it + 1))) / (np.sqrt(S[k] / (1 - 0.999 ** (it + 1))) + 1e-8)

final_va = curve_bpc[-1]
final_tr = bits_per_char(tr[:50000])
nparams = sum(v.size for v in P.values())
samples["cold"] = sample("the ", 150, temp=0.5, seed=7)
base = {n: kn_bits(tr_text, va_text, n) for n in (1, 2, 3, 4, 5)}
print(f"params {nparams}  clipped steps {clipped}/{STEPS}")
print(f"final val bpc {final_va:.3f} (ppl/char {2**final_va:.2f})  train(first 50k) {final_tr:.3f}")
for n, (b, size) in base.items():
    print(f"{n}-gram  val bpc {b:.3f}  distinct {n}-grams {size}")
chars_per_step = B * T
print("chars seen", STEPS * chars_per_step, "epochs", STEPS * chars_per_step / len(tr))
for k, s in samples.items():
    print(k, "|", s)

# ================================================================ figure: training
names = {1: "unigram", 2: "bigram", 3: "trigram", 4: "4-gram", 5: "5-gram"}
fig, ax = lm.figure(4.0, aspect=0.66)          # right-hand labels widen the saved bbox to ~text width
x = np.array(curve_steps) * chars_per_step / 1e6
YTOP = 3.45                               # the unigram line (4.07) sits above the frame
for n, (b, _) in base.items():
    if b < YTOP:
        ax.axhline(b, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(x[-1] * 1.015, b, f"{names[n]}  {b:.2f}", va="center", ha="left",
                fontsize=7.5, color="#666666")
ax.text(x[-1] * 1.015, YTOP, f"unigram  {base[1][0]:.2f} (higher)",
        va="top", ha="left", fontsize=7.5, color="#666666")
ax.plot(x, curve_bpc, color=lm.ACCENT, lw=2.0, zorder=3)
ax.plot(x[-1], curve_bpc[-1], "o", color=lm.ACCENT, ms=4, zorder=4)
# where the RNN overtakes the trigram and the 4-gram
for n, dy, lab in ((3, 0.42, "passes the trigram"), (4, 0.19, "passes the 4-gram")):
    k = int(np.nonzero(np.array(curve_bpc) < base[n][0])[0][0])
    ax.plot(x[k], curve_bpc[k], "o", ms=3.5, mfc="white", mec=lm.ACCENT, mew=1.1, zorder=5)
    lm.annotate(ax, f"{lab}\nafter {x[k]:.1f}M characters", xy=(x[k], curve_bpc[k] + 0.02),
                xytext=(x[k] + 0.4, curve_bpc[k] + dy), color=lm.ACCENT)
    print(f"RNN passes the {n}-gram at step {curve_steps[k]} ({x[k]:.2f}M chars)")
ax.text(x[-1] * 1.015, curve_bpc[-1] - 0.03, f"RNN  {curve_bpc[-1]:.2f}", color=lm.ACCENT,
        fontsize=7.5, ha="left", va="center", fontweight="bold")
ax.text(0.5, YTOP - 0.04, "(the curve starts at %.2f)" % curve_bpc[0], color=lm.ACCENT,
        fontsize=7.5, ha="left", va="top")
ax.set_xlim(0, x[-1])
ax.set_ylim(1.5, YTOP)
ax.set_xlabel("training characters processed (millions)")
ax.set_ylabel("validation bits per character")
lm.save(fig, __file__, "ch03_training")

# ================================================================ figure: samples
rows = [(0, "before training"), (200, "200 updates"), (1000, "1,000 updates"),
        (5000, "5,000 updates"), ("cold", "5,000 updates,\ntemperature 0.5")]
W = 72
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.0))
y = 0.98
for key, label in rows:
    s = samples[key]
    lines = textwrap.wrap(s, W)[:2]
    fig.text(0.0, y, label, ha="left", va="top", fontsize=8, color=lm.ACCENT,
             fontweight="bold", linespacing=1.15)
    for j, ln in enumerate(lines):
        fig.text(0.205, y - j * 0.075, ln, ha="left", va="top", family="DejaVu Sans Mono",
                 fontsize=7.3, color=lm.INK)
    y -= 0.205
    if key != "cold":
        fig.add_artist(plt.Line2D([0, 1], [y + 0.04, y + 0.04], color="#DDDDDD", lw=0.6))
lm.save(fig, __file__, "ch03_samples")

# ================================================================ figure: surprisal
# Run the trained model over the validation set once, keeping hidden states.
hv = np.zeros((len(va), H))
logp = np.zeros(len(va))
h1 = np.zeros(H)
for i in range(len(va) - 1):
    h1 = step_h(va[i], h1)
    hv[i] = h1
    logp[i + 1] = log_softmax(h1 @ P["Why"] + P["by"])[va[i + 1]]
surpr = -logp / math.log(2)          # surprisal of char i given chars < i

# mean surprisal by position within word (position 1 = first letter)
pos_in_word = np.zeros(len(va), dtype=int)
for i in range(1, len(va)):
    pos_in_word[i] = 0 if va_text[i] == " " else pos_in_word[i - 1] + 1
mask = np.arange(len(va)) > 200
by_pos = [surpr[mask & (pos_in_word == k)].mean() for k in range(1, 9)]
space_s = surpr[mask & (pos_in_word == 0)].mean()
print("mean surprisal by position in word:", np.round(by_pos, 2), "space:", round(space_s, 2))

phrase = "the rays which are least refrangible"
start = va_text.find(phrase)
if start < 0:
    start = va_text.find(" the ", 3000) + 1
seg = va_text[start:start + 48]
print("surprisal passage:", repr(seg), "start", start)
s_seg = surpr[start:start + len(seg)]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                             gridspec_kw=dict(width_ratios=[3.2, 1], wspace=0.22))
xs = np.arange(len(seg))
cols = [lm.CORAL if (c != " " and (k == 0 or seg[k - 1] == " ")) else
        (lm.GRAY if c == " " else lm.ACCENT) for k, c in enumerate(seg)]
a1.bar(xs, s_seg, width=0.78, color=cols, lw=0)
a1.set_xticks(xs)
a1.set_xticklabels(["\u2423" if c == " " else c for c in seg], family="DejaVu Sans Mono",
                   fontsize=7.2)
a1.tick_params(axis="x", length=0, pad=2)
a1.set_xlim(-0.7, len(seg) - 0.3)
a1.set_ylabel("surprisal (bits)")
a1.set_title("(a) one validation passage", loc="left", fontsize=8.5)
a1.text(0.99, 0.96, "first letter of a word", color=lm.CORAL, fontsize=7.5,
        transform=a1.transAxes, ha="right", va="top")
a1.text(0.99, 0.84, "later letters", color=lm.ACCENT, fontsize=7.5,
        transform=a1.transAxes, ha="right", va="top")
a1.text(0.99, 0.72, "space", color=lm.GRAY, fontsize=7.5,
        transform=a1.transAxes, ha="right", va="top")
a2.bar(np.arange(1, 9), by_pos, color=[lm.CORAL] + [lm.ACCENT] * 7, width=0.7, lw=0)
a2.set_xticks(range(1, 9))
a2.set_xlabel("position in word")
a2.set_title("(b) average, all validation", loc="left", fontsize=8.5)
a2.set_ylim(0, max(by_pos) * 1.15)
lm.save(fig, __file__, "ch03_surprisal")

# ================================================================ figure: neuron
# feature: "the character just read is the first letter of a word"
word_start = np.array([c != " " and i > 0 and va_text[i - 1] == " "
                       for i, c in enumerate(va_text)], dtype=float)
feat = word_start[mask]
A = hv[mask]
corr = [np.corrcoef(A[:, j], feat)[0, 1] for j in range(H)]
j_best = int(np.nanargmax(np.abs(corr)))
sgn = np.sign(corr[j_best])
print(f"unit {j_best}: corr with word-start {corr[j_best]:.3f};"
      f" median |corr| over units {np.nanmedian(np.abs(corr)):.3f}")
start2 = va_text.find(" ", 20000) + 1
nl, W2 = 4, 62
act = sgn * hv[start2:start2 + nl * W2, j_best]
txt = va_text[start2:start2 + nl * W2]
cm = LinearSegmentedColormap.from_list("nd", [lm.BLUE, "#FFFFFF", lm.CORAL])
fig, ax = plt.subplots(figsize=(lm.WIDTHS["wide"], 1.55))
ax.set_xlim(0, W2)
ax.set_ylim(nl, 0)
ax.axis("off")
for k, c in enumerate(txt):
    r, cpos = divmod(k, W2)
    ax.add_patch(plt.Rectangle((cpos, r + 0.08), 1, 0.84, color=cm(0.5 + 0.5 * act[k]), lw=0))
    ax.text(cpos + 0.5, r + 0.52, "\u00b7" if c == " " else c, ha="center", va="center",
            family="DejaVu Sans Mono", fontsize=7.6, color=lm.INK)
lm.save(fig, __file__, "ch03_neuron")
print("neuron sign", sgn, "unit", j_best)
