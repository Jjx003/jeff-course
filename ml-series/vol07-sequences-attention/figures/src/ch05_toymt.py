"""Chapter 5: a toy translation task, learned with and without attention.

The toy language. English-like sentences  NP V NP (P NP){0..4}, where
NP = DET [PRE] [POST]{0..2} N. The French-like side keeps "pre" adjectives
(big, small, old) before the noun, moves the others (colours, "european",
"economic") after it in reverse order, makes articles and adjectives agree
with the noun's gender, and turns "saw"/"found" into two words ("a vu",
"a trouvé"). Example:
    a big green house saw the european economic area
    une grande maison verte a vu la zone économique européenne

Two GRU encoder-decoders, identical except for attention, are trained from
scratch in NumPy (hand-written backprop, gradient-checked) with the same
budget: bidirectional encoder (64 units per direction), 64-unit decoder,
32-dim embeddings, Adam, gradient clipping at 1, 1,500 updates of 64 pairs.
  * "fixed context": the decoder sees c = [forward final; backward final] at
    every step (Cho et al. 2014 style).
  * "attention": additive (Bahdanau) attention over all 2x64-dim annotations.

Figures:
  ch05_bottleneck.pdf  fixed-context model: (a) perfect-translation rate vs
                       length, (b) next-word accuracy by length and position.
  ch05_compare.pdf     both models: (a) validation loss during training,
                       (b) perfect-translation rate vs length.
  ch05_alignment.pdf   attention weights for two test sentences, true
                       alignment marked.
  ch05_emergence.pdf   attention weights for one sentence during training.
Runtime: about two minutes on one CPU core. The trained results are cached in
the system temp directory, keyed by a hash of the training code, so that edits
to the plotting code below do not retrain.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

# ============================================================ language
NOUNS = {"cat": ("chat", 0), "dog": ("chien", 0), "garden": ("jardin", 0),
         "book": ("livre", 0), "house": ("maison", 1), "river": ("rivière", 1),
         "area": ("zone", 1), "table": ("table", 1)}           # 0 = masc., 1 = fem.
PRE = {"big": ("grand", "grande"), "small": ("petit", "petite"), "old": ("vieux", "vieille")}
POST_GROUPS = [{"red": ("rouge", "rouge"), "black": ("noir", "noire"),
                "green": ("vert", "verte")},
               {"european": ("européen", "européenne")},
               {"economic": ("économique", "économique")}]
POST = {k: v for g in POST_GROUPS for k, v in g.items()}
DET = {"the": ("le", "la"), "a": ("un", "une"), "an": ("un", "une")}
VERB = {"saw": ["a", "vu"], "found": ["a", "trouvé"], "likes": ["aime"], "follows": ["suit"]}
PREP = {"on": "sur", "in": "dans", "with": "avec", "under": "sous", "behind": "derrière"}

SRC_WORDS = ["<pad>"] + list(DET) + list(NOUNS) + list(PRE) + list(POST) + list(VERB) \
    + list(PREP)
_t = {w for d in (DET, PRE, POST) for v in d.values() for w in v}
_t |= {v[0] for v in NOUNS.values()} | {w for v in VERB.values() for w in v}
_t |= set(PREP.values())
TGT_WORDS = ["<pad>", "<s>", "</s>"] + sorted(_t)
SI = {w: i for i, w in enumerate(SRC_WORDS)}
TI = {w: i for i, w in enumerate(TGT_WORDS)}
BOS, EOS = TI["<s>"], TI["</s>"]


def translate(eng):
    """French-like translation of an English token list, plus the alignment
    (for each French word, the index of the English word it comes from)."""
    out, al, i = [], [], 0
    while i < len(eng):
        w = eng[i]
        if w in VERB:
            out += VERB[w]; al += [i] * len(VERB[w]); i += 1
        elif w in PREP:
            out.append(PREP[w]); al.append(i); i += 1
        else:                       # a noun phrase: DET adjectives... NOUN
            j = i + 1
            while eng[j] not in NOUNS:
                j += 1
            g = NOUNS[eng[j]][1]
            adjs = list(range(i + 1, j))
            pre = [k for k in adjs if eng[k] in PRE]
            post = [k for k in adjs if eng[k] in POST]
            out.append(DET[eng[i]][g]); al.append(i)
            for k in pre:
                out.append(PRE[eng[k]][g]); al.append(k)
            out.append(NOUNS[eng[j]][0]); al.append(j)
            for k in reversed(post):
                out.append(POST[eng[k]][g]); al.append(k)
            i = j + 1
    return out, al


def noun_phrase(rng):
    pre = [str(rng.choice(list(PRE)))] if rng.random() < 0.4 else []
    k = int(rng.choice([0, 1, 1, 2, 2]))
    groups = sorted(rng.choice(3, size=k, replace=False)) if k else []
    post = [str(rng.choice(list(POST_GROUPS[g]))) for g in groups]
    det = str(rng.choice(["the", "a"]))
    words = pre + post + [str(rng.choice(list(NOUNS)))]
    if det == "a" and words[0][0] in "aeiou":
        det = "an"
    return [det] + words


def sentence(rng):
    eng = noun_phrase(rng) + [str(rng.choice(list(VERB)))] + noun_phrase(rng)
    for _ in range(int(rng.integers(0, 5))):
        eng += [str(rng.choice(list(PREP)))] + noun_phrase(rng)
    return eng


def encode_batch(engs):
    frs = [translate(e)[0] for e in engs]
    B, S, T = len(engs), max(map(len, engs)), max(map(len, frs)) + 1
    X, Yin, Yout = (np.zeros((B, n), int) for n in (S, T, T))
    for b, (e, f) in enumerate(zip(engs, frs)):
        X[b, :len(e)] = [SI[w] for w in e]
        ids = [TI[w] for w in f]
        Yin[b, :len(ids) + 1] = [BOS] + ids
        Yout[b, :len(ids) + 1] = ids + [EOS]
    return X, Yin, Yout


# ============================================================ model
DT = np.float32
def sig(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def gru_init(rng, nin, H):
    s = 1 / math.sqrt(nin + H)
    return {"W": rng.normal(0, s, (nin, 3 * H)), "b": np.zeros(3 * H),
            "U": rng.normal(0, s, (H, 2 * H)), "Un": rng.normal(0, s, (H, H))}


def gru_fwd(p, x, h, m):
    """GRU step (Cho et al. 2014); rows of m that are 0 keep the old state."""
    H = h.shape[1]
    gx = x @ p["W"] + p["b"]
    gh = h @ p["U"]
    z = sig(gx[:, :H] + gh[:, :H])
    r = sig(gx[:, H:2 * H] + gh[:, H:])
    rh = r * h
    n = np.tanh(gx[:, 2 * H:] + rh @ p["Un"])
    out = m[:, None] * ((1 - z) * n + z * h) + (1 - m[:, None]) * h
    return out, (x, h, m, z, r, rh, n)


def gru_bwd(p, g, cache, dout):
    x, h, m, z, r, rh, n = cache
    dhn = m[:, None] * dout
    dh = (1 - m[:, None]) * dout + dhn * z
    dz, dn = dhn * (h - n), dhn * (1 - z)
    dan = dn * (1 - n * n)
    g["Un"] += rh.T @ dan
    drh = dan @ p["Un"].T
    dh += drh * r
    daz, dar = dz * z * (1 - z), drh * h * r * (1 - r)
    dgx = np.concatenate([daz, dar, dan], 1)
    g["W"] += x.T @ dgx
    g["b"] += dgx.sum(0)
    dgh = np.concatenate([daz, dar], 1)
    g["U"] += h.T @ dgh
    dh += dgh @ p["U"].T
    return dgx @ p["W"].T, dh


class Seq2Seq:
    def __init__(self, attention, E=32, H=64, A=48, seed=0):
        rng = np.random.default_rng(seed)
        self.att, self.H = attention, H
        P = {"Es": rng.normal(0, 0.3, (len(SRC_WORDS), E)),
             "Et": rng.normal(0, 0.3, (len(TGT_WORDS), E)),
             "Ws": rng.normal(0, 1 / math.sqrt(2 * H), (2 * H, H)), "bs": np.zeros(H),
             "Wo": rng.normal(0, 1 / math.sqrt(3 * H), (3 * H, len(TGT_WORDS))),
             "bo": np.zeros(len(TGT_WORDS))}
        for pre, nin in (("f", E), ("r", E), ("d", E + 2 * H)):
            P.update({pre + k: v for k, v in gru_init(rng, nin, H).items()})
        if attention:
            P["Wa"] = rng.normal(0, 1 / math.sqrt(H), (H, A))
            P["Ua"] = rng.normal(0, 1 / math.sqrt(2 * H), (2 * H, A))
            P["va"] = rng.normal(0, 1 / math.sqrt(A), A)
        self.P = {k: v.astype(DT) for k, v in P.items()}

    def sub(self, pre):
        return {k: self.P[pre + k] for k in ("W", "b", "U", "Un")}

    def encode(self, X):
        P, H = self.P, self.H
        B, S = X.shape
        M = (X > 0).astype(DT)
        ex = P["Es"][X]
        hf = np.zeros((B, H), DT)
        hr = np.zeros((B, H), DT)
        F, R = np.zeros((B, S, H), DT), np.zeros((B, S, H), DT)
        cf, cr = [None] * S, [None] * S
        for t in range(S):
            hf, cf[t] = gru_fwd(self.sub("f"), ex[:, t], hf, M[:, t]); F[:, t] = hf
        for t in reversed(range(S)):
            hr, cr[t] = gru_fwd(self.sub("r"), ex[:, t], hr, M[:, t]); R[:, t] = hr
        sfin = np.concatenate([hf, R[:, 0]], 1)
        enc = dict(X=X, M=M, ex=ex, cf=cf, cr=cr, Hann=np.concatenate([F, R], 2),
                   sfin=sfin, s0=np.tanh(sfin @ P["Ws"] + P["bs"]))
        enc["UH"] = enc["Hann"] @ P["Ua"] if self.att else None
        return enc

    def step(self, s, y, enc):
        P = self.P
        ey = P["Et"][y]
        a = pre = None
        if self.att:
            pre = np.tanh((s @ P["Wa"])[:, None, :] + enc["UH"])
            e = np.where(enc["M"] > 0, pre @ P["va"], -1e9)
            a = np.exp(e - e.max(1, keepdims=True))
            a /= a.sum(1, keepdims=True)
            c = np.matmul(a[:, None, :], enc["Hann"])[:, 0]
        else:
            c = enc["sfin"]
        s2, gc = gru_fwd(self.sub("d"), np.concatenate([ey, c], 1), s,
                         np.ones(len(y), DT))
        oin = np.concatenate([s2, c], 1)
        return s2, oin @ P["Wo"] + P["bo"], (y, s, a, c, pre, gc, oin)

    def loss_and_grad(self, X, Yin, Yout, grad=True):
        P, H = self.P, self.H
        enc = self.encode(X)
        B, T = Yin.shape
        Mt = (Yout > 0).astype(DT)
        ntok = Mt.sum()
        s, caches, probs, loss = enc["s0"], [], [], 0.0
        for t in range(T):
            s, logits, cache = self.step(s, Yin[:, t], enc)
            pr = np.exp(logits - logits.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            loss -= float((np.log(pr[np.arange(B), Yout[:, t]] + 1e-30) * Mt[:, t]).sum())
            caches.append(cache); probs.append(pr)
        loss /= ntok
        if not grad:
            return loss
        G = {k: np.zeros_like(v) for k, v in P.items()}
        gd = {k: np.zeros_like(v) for k, v in self.sub("d").items()}
        dHann = np.zeros_like(enc["Hann"])
        dUH = np.zeros_like(enc["UH"]) if self.att else None
        dc_fixed = np.zeros_like(enc["sfin"])
        ds = np.zeros((B, H), DT)
        E = P["Et"].shape[1]
        for t in reversed(range(T)):
            y, sp, a, c, pre, gc, oin = caches[t]
            dl = probs[t].copy()
            dl[np.arange(B), Yout[:, t]] -= 1
            dl *= (Mt[:, t] / ntok)[:, None]
            G["Wo"] += oin.T @ dl; G["bo"] += dl.sum(0)
            doin = dl @ P["Wo"].T
            dxin, ds = gru_bwd(self.sub("d"), gd, gc, ds + doin[:, :H])
            np.add.at(G["Et"], y, dxin[:, :E])
            dc = doin[:, H:] + dxin[:, E:]
            if not self.att:
                dc_fixed += dc
                continue
            dHann += a[:, :, None] * dc[:, None, :]          # c = sum_j a_j h_j
            da = np.matmul(enc["Hann"], dc[:, :, None])[:, :, 0]
            de = a * (da - (a * da).sum(1, keepdims=True))   # softmax backward
            G["va"] += de.reshape(-1) @ pre.reshape(-1, pre.shape[2])
            dpre = de[:, :, None] * P["va"] * (1 - pre * pre)
            dsW = dpre.sum(1)
            G["Wa"] += sp.T @ dsW
            ds += dsW @ P["Wa"].T
            dUH += dpre
        for k in gd:
            G["d" + k] += gd[k]
        if self.att:
            G["Ua"] += enc["Hann"].reshape(-1, 2 * H).T @ dUH.reshape(-1, dUH.shape[2])
            dHann += dUH @ P["Ua"].T
        da0 = ds * (1 - enc["s0"] ** 2)
        G["Ws"] += enc["sfin"].T @ da0; G["bs"] += da0.sum(0)
        dsfin = da0 @ P["Ws"].T + dc_fixed
        gf = {k: np.zeros_like(v) for k, v in self.sub("f").items()}
        gr = {k: np.zeros_like(v) for k, v in self.sub("r").items()}
        dex = np.zeros_like(enc["ex"])
        S = X.shape[1]
        dh = dsfin[:, :H].copy()
        for t in reversed(range(S)):
            dx, dh = gru_bwd(self.sub("f"), gf, enc["cf"][t], dh + dHann[:, t, :H])
            dex[:, t] += dx
        dh = dsfin[:, H:].copy()
        for t in range(S):
            dx, dh = gru_bwd(self.sub("r"), gr, enc["cr"][t], dh + dHann[:, t, H:])
            dex[:, t] += dx
        for k in gf:
            G["f" + k] += gf[k]; G["r" + k] += gr[k]
        np.add.at(G["Es"], X, dex)
        return loss, G

    def greedy(self, X, maxlen):
        enc = self.encode(X)
        y, s = np.full(len(X), BOS), enc["s0"]
        outs, atts = [], []
        for _ in range(maxlen):
            s, logits, cache = self.step(s, y, enc)
            y = logits.argmax(1)
            outs.append(y); atts.append(cache[2])
        return np.stack(outs, 1), (np.stack(atts, 1) if self.att else None)

    def attention_tf(self, X, Yin):
        """attention weights when the decoder is fed the true French prefix"""
        enc = self.encode(X)
        s, atts = enc["s0"], []
        for t in range(Yin.shape[1]):
            s, _, cache = self.step(s, Yin[:, t], enc)
            atts.append(cache[2])
        return np.stack(atts, 1)

    def teacher_forced_correct(self, X, Yin, Yout):
        enc = self.encode(X)
        s, right = enc["s0"], []
        for t in range(Yin.shape[1]):
            s, logits, _ = self.step(s, Yin[:, t], enc)
            right.append(logits.argmax(1) == Yout[:, t])
        return np.stack(right, 1)


def strip(ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        out.append(int(i))
    return out


# ============================================================ experiment
STEPS, BATCH, LR = 1500, 64, 3e-3
SNAPS = [0, 25, 50, 100, 200, STEPS]
SHOW = ["a big green house saw the european economic area".split(),
        ("the small black cat found an old table behind the red river "
         "with a european book").split()]


def train(att):
    model = Seq2Seq(att, seed=0)
    rng = np.random.default_rng(1)
    val = encode_batch([sentence(np.random.default_rng(10_000 + i)) for i in range(256)])
    Xs = encode_batch([SHOW[0]])
    M = {k: np.zeros_like(v) for k, v in model.P.items()}
    V = {k: np.zeros_like(v) for k, v in model.P.items()}
    curve, snaps = [], []
    for it in range(STEPS + 1):
        if it % 25 == 0:
            curve.append((it, model.loss_and_grad(*val, grad=False)))
        if att and it in SNAPS:
            snaps.append(model.attention_tf(Xs[0], Xs[1])[0])
        if it == STEPS:
            break
        loss, G = model.loss_and_grad(*encode_batch([sentence(rng) for _ in range(BATCH)]))
        gn = math.sqrt(sum(float((g * g).sum()) for g in G.values()))
        if gn > 1.0:
            G = {k: g / gn for k, g in G.items()}
        lr = LR * (0.1 + 0.45 * (1 + math.cos(math.pi * it / STEPS)))
        for k in model.P:
            M[k] = 0.9 * M[k] + 0.1 * G[k]
            V[k] = 0.999 * V[k] + 0.001 * G[k] ** 2
            model.P[k] -= (lr * M[k] / (1 - 0.9 ** (it + 1))
                           / (np.sqrt(V[k] / (1 - 0.999 ** (it + 1))) + 1e-8)).astype(DT)
        if (it + 1) % 250 == 0:
            print(f"  att={att} step {it + 1}: train loss {loss:.4f}", flush=True)
    return model, np.array(curve), snaps


def evaluate(model, tests):
    perfect, lens = [], []
    tf = {}
    for i in range(0, len(tests), 250):
        chunk = tests[i:i + 250]
        X, Yin, Yout = encode_batch(chunk)
        out, _ = model.greedy(X, Yout.shape[1] + 3)
        right = model.teacher_forced_correct(X, Yin, Yout)
        for b, e in enumerate(chunk):
            ref = [TI[w] for w in translate(e)[0]]
            perfect.append(strip(out[b]) == ref)
            lens.append(len(e))
            tf.setdefault(len(e), []).append(right[b, :len(ref) + 1])
    return np.array(perfect), np.array(lens), tf


def beam_search(model, x, k, maxlen):
    enc = model.encode(x[None])
    beams, done = [(0.0, [BOS], enc["s0"][0])], []
    for _ in range(maxlen):
        cand = []
        S = np.stack([b[2] for b in beams])
        y = np.array([b[1][-1] for b in beams])
        encb = {kk: (np.repeat(v, len(beams), 0) if isinstance(v, np.ndarray) else v)
                for kk, v in enc.items()}
        s2, logits, _ = model.step(S, y, encb)
        logp = logits - logits.max(1, keepdims=True)
        logp -= np.log(np.exp(logp).sum(1, keepdims=True))
        for bi, (lp, seq, _) in enumerate(beams):
            for w in np.argsort(-logp[bi])[:k]:
                cand.append((lp + float(logp[bi, w]), seq + [int(w)], s2[bi]))
        cand.sort(key=lambda c: -c[0])
        beams = []
        for c in cand[:k]:
            (done if c[1][-1] == EOS else beams).append(c)
        if not beams:
            break
    best = max(done + beams, key=lambda c: c[0])
    return strip(best[1][1:])


# ===== evaluation
SRC_TEXT = open(__file__).read()
TMP = pathlib.Path(tempfile.gettempdir())


def cache_path(tag, marker):
    h = hashlib.sha1(SRC_TEXT.split(marker)[0].encode()).hexdigest()[:12]
    return TMP / f"lm_ch05_toymt_{tag}_{h}.npz"


mcache = cache_path("models", "# ===== " + "evaluation")
models = {}
if mcache.exists():
    Z = dict(np.load(mcache, allow_pickle=True))
    for att, tag in ((False, "fix"), (True, "att")):
        models[tag] = Seq2Seq(att)
        models[tag].P = Z[tag + "_P"].item()
    print("loaded cached models", mcache)
else:
    Z = {}
    for att, tag in ((False, "fix"), (True, "att")):
        model, curve, snaps = train(att)
        models[tag] = model
        Z[tag + "_P"] = np.array(model.P, dtype=object)
        Z[tag + "_curve"] = curve
        if att:
            Z["snaps"] = np.array(snaps)
    np.savez(mcache, **Z)

rcache = cache_path("results", "# ===== " + "plotting")
if rcache.exists():
    R = dict(np.load(rcache, allow_pickle=True))
    print("loaded cached results", rcache)
else:
    R = {"fix_curve": Z["fix_curve"], "att_curve": Z["att_curve"], "snaps": Z["snaps"]}
    test_rng = np.random.default_rng(777)
    tests = [sentence(test_rng) for _ in range(3000)]
    for tag in ("fix", "att"):
        model = models[tag]
        perfect, lens, tf = evaluate(model, tests)
        R[tag + "_perfect"], R["lens"] = perfect, lens
        L = [n for n in sorted(tf) if len(tf[n]) >= 20]
        acc = np.full((len(L), max(L) + 8), np.nan)
        for i, n in enumerate(L):
            m = np.array([r[:min(len(r) for r in tf[n])] for r in tf[n]]).mean(0)
            acc[i, :len(m)] = m
        R[tag + "_tf"], R["tf_lens"] = acc, np.array(L)
        print(f"{tag}: perfect {perfect.mean():.3f}", flush=True)
    for j, e in enumerate(SHOW):
        X = encode_batch([e])
        out, _ = models["att"].greedy(X[0], X[1].shape[1] + 3)
        R[f"show{j}_greedy_ok"] = strip(out[0]) == [TI[w] for w in translate(e)[0]]
        R[f"show{j}_att"] = models["att"].attention_tf(X[0], X[1])[0]
    mid = [e for e in tests if 10 <= len(e) <= 17][:300]
    res = []
    for k in (1, 2, 4, 8):
        ok = [beam_search(models["fix"], encode_batch([e])[0][0], k, len(e) + 8)
              == [TI[w] for w in translate(e)[0]] for e in mid]
        res.append((k, np.mean(ok)))
        print(f"  beam k={k}: perfect on {len(mid)} sentences of 10-17 words {np.mean(ok):.3f}",
              flush=True)
    R["beam"] = np.array(res)
    np.savez(rcache, **R)

# ===== plotting
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

lens = R["lens"]
bins = [(5, 9), (10, 13), (14, 17), (18, 21), (22, 25), (26, 29), (30, 36)]
centers = [0.5 * (a + b) for a, b in bins]


def by_bin(perfect):
    return np.array([perfect[(lens >= a) & (lens <= b)].mean() for a, b in bins])


print("bin counts", [int(((lens >= a) & (lens <= b)).sum()) for a, b in bins])
print("fixed perfect by bin", by_bin(R["fix_perfect"]).round(3))
print("att perfect by bin", by_bin(R["att_perfect"]).round(3))
print("beam", R["beam"])
for tag in ("fix", "att"):
    print(tag, "final val loss", R[tag + "_curve"][-1])

# ---- ch05_bottleneck
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                             gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.25]))
pf = by_bin(R["fix_perfect"])
a1.plot(centers, pf, "-o", color=lm.ACCENT, ms=4)
a1.set_ylim(0, 1.05)
a1.set_xlim(4, 36)
a1.set_xlabel("source sentence length (words)")
a1.set_ylabel("sentences translated perfectly")
a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
a1.set_title("(a) one fixed vector for the whole sentence", loc="left", fontsize=8.5)
tl, acc = R["tf_lens"], R["fix_tf"]
show = tl <= 36
im = a2.imshow(1 - acc[show, :38], origin="lower", aspect="auto", cmap=lm.cmap(),
               vmin=0, vmax=0.5, extent=(0.5, 38.5, tl[show][0] - 0.5, tl[show][-1] + 0.5),
               interpolation="nearest")
a2.set_xlabel("position in the French output")
a2.set_ylabel("source length")
a2.set_title("(b) next-word error rate, given the true prefix", loc="left", fontsize=8.5)
cb = fig.colorbar(im, ax=a2, fraction=0.05, pad=0.03)
cb.ax.tick_params(labelsize=7)
cb.set_ticks([0, 0.25, 0.5])
cb.set_ticklabels(["0%", "25%", "50%+"])
cb.outline.set_linewidth(0.4)
lm.save(fig, __file__, "ch05_bottleneck")

# ---- ch05_compare
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                             gridspec_kw=dict(wspace=0.3))
for tag, col, lab, xy in (("fix", lm.GRAY, "fixed context", (760, 1.05)),
                          ("att", lm.ACCENT, "attention", (900, 0.03))):
    c = R[tag + "_curve"]
    a1.semilogy(c[:, 0], c[:, 1], color=col)
    a1.text(*xy, lab, color=col, fontsize=8.5)
a1.set_xlabel("training updates")
a1.set_ylabel("validation loss (nats/word)")
a1.set_title("(a) learning, same budget", loc="left", fontsize=8.5)
for tag, col, lab, xy in (("fix", lm.GRAY, "fixed context", (17.5, 0.42)),
                          ("att", lm.ACCENT, "attention", (21, 0.92))):
    p = by_bin(R[tag + "_perfect"])
    a2.plot(centers, p, "-o", color=col, ms=4)
    a2.text(*xy, lab, color=col, fontsize=8.5, va="center")
a2.set_ylim(0, 1.05)
a2.set_xlim(4, 36)
a2.set_xlabel("source sentence length (words)")
a2.set_ylabel("translated perfectly")
a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
a2.set_title("(b) the bottleneck removed", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_compare")


# ---- ch05_alignment
def heat(ax, A, src, out, true_al=None, fs=7.5):
    ax.imshow(A, cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(src)))
    ax.set_xticklabels(src, rotation=55, ha="right", fontsize=fs, rotation_mode="anchor")
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels(out, fontsize=fs)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if true_al is not None:
        for i, j in enumerate(true_al):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=lm.GOLD, lw=1.0))


fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.55),
                             gridspec_kw=dict(wspace=0.42, width_ratios=[9, 16]))
for ax, j in ((a1, 0), (a2, 1)):
    fr, al = translate(SHOW[j])
    print("greedy output correct:", R[f"show{j}_greedy_ok"])
    heat(ax, R[f"show{j}_att"], SHOW[j], fr + ["</s>"], al, fs=7.5 if j == 0 else 7)
a1.set_title("(a)", loc="left", fontsize=8.5)
a2.set_title("(b)", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_alignment")

# ---- ch05_emergence
fig, axes = plt.subplots(1, len(SNAPS), figsize=(lm.WIDTHS["wide"], 1.75),
                         gridspec_kw=dict(wspace=0.12))
fr0, _ = translate(SHOW[0])
n0 = len(fr0) + 1
for ax, A, st in zip(axes, R["snaps"], SNAPS):
    ax.imshow(A[:n0], cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
    ax.set_title(f"{st:,} updates" if st else "untrained", fontsize=8)
axes[0].set_ylabel("French word", fontsize=7.5)
axes[0].set_xlabel("English word", fontsize=7.5)
lm.save(fig, __file__, "ch05_emergence")
