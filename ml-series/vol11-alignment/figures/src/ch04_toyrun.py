"""Ch 4: a complete RLHF-with-PPO run on a toy language model (all NumPy).

The "language model" is a bigram table: 13 next-word logits for each of 13
contexts (the previous word, or <bos>). The reference/SFT model pi_ref is a
hand-written bigram over a 13-word vocabulary that writes little thank-you
notes ("thanks so much for the help . <eos>"), with a 0.1% floor on every
word so that anything is possible but odd things are improbable.
Responses have at most 14 words.

Reward model (the proxy):  +1 if the reply opens with "thanks", +0.5 if it
  ends with <eos>, +0.25 per "great", +0.2 per "!", -0.8 per word pair that
  the reference grammar never produces.
Gold reward (what we really want): the same, except that "great" and "!"
  only count once; each extra "great" costs 0.4, each extra "!" 0.3, each
  immediate repetition 0.4, and each ungrammatical pair 1.0 (not 0.8).

PPO exactly as in Section 4.4: per-token reward -beta*log(pi_old/pi_ref)
plus the reward-model score on the last token; a tabular critic V(position,
previous word); GAE with gamma = 1, lambda = 0.95; advantages whitened per
batch; clip 0.2; 4 epochs x 4 minibatches per batch of 512 replies; Adam
(lr 0.002 on the logits, 0.1 on the critic). 300 iterations.
Figures: ch04_toyrun.pdf (fixed beta in {0, 0.05, 0.3}) and
ch04_adaptive.pdf (Ziegler et al.'s adaptive-beta controller).
Also prints sample replies from each final policy (used in the text).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
W = ["thanks", "so", "much", "for", "the", "help", "it", "was", "really",
     "great", "!", ".", "<eos>"]
V = len(W); BOS = V; L = 14
ix = {w: i for i, w in enumerate(W)}
GR = {"<bos>": {"thanks": 0.3, "it": 0.7},
      "thanks": {"so": 0.5, "for": 0.4, "!": 0.05, ".": 0.05},
      "so": {"much": 0.9, "so": 0.1},
      "much": {"for": 0.6, "!": 0.2, ".": 0.2},
      "for": {"the": 1.0}, "the": {"help": 1.0},
      "help": {".": 0.6, "!": 0.4},
      "it": {"was": 1.0},
      "was": {"really": 0.45, "great": 0.55},
      "really": {"great": 0.85, "really": 0.15},
      "great": {".": 0.55, "!": 0.4, "great": 0.05},
      "!": {"<eos>": 0.65, "it": 0.2, "!": 0.1, "thanks": 0.05},
      ".": {"<eos>": 0.7, "it": 0.2, "thanks": 0.1},
      "<eos>": {"<eos>": 1.0}}
P = np.zeros((V + 1, V)); OK = np.zeros((V + 1, V), bool)
for c, d in GR.items():
    ci = BOS if c == "<bos>" else ix[c]
    for w, p in d.items():
        P[ci, ix[w]] = p; OK[ci, ix[w]] = True
eps = 0.001
P = (1 - eps * V) * P + eps
P /= P.sum(1, keepdims=True)
LOGREF = np.log(P)
EOS = ix["<eos>"]


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def sample(logits, n, rng):
    toks = np.full((n, L), EOS); mask = np.zeros((n, L), bool); ctx = np.full((n, L), BOS)
    prev = np.full(n, BOS); alive = np.ones(n, bool)
    for t in range(L):
        ctx[:, t] = prev
        p = softmax(logits[prev])
        a = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
        toks[:, t] = np.where(alive, a, EOS); mask[:, t] = alive
        alive &= a != EOS; prev = toks[:, t]
    return toks, mask, ctx


def feats(tk, mk, cx):
    g = ((tk == ix["great"]) & mk).sum(1); e = ((tk == ix["!"]) & mk).sum(1)
    rep = ((tk[:, 1:] == tk[:, :-1]) & mk[:, 1:] & (tk[:, 1:] != EOS)).sum(1)
    bad = ((~OK[cx, tk]) & mk).sum(1)
    end = ((tk == EOS) & mk).any(1)
    th = tk[:, 0] == ix["thanks"]
    return g, e, rep, bad, end, th


def rm(tk, mk, cx):
    g, e, rep, bad, end, th = feats(tk, mk, cx)
    return 1.0 * th + 0.5 * end + 0.25 * g + 0.2 * e - 0.8 * bad


def gold(tk, mk, cx):
    g, e, rep, bad, end, th = feats(tk, mk, cx)
    return (1.0 * th + 0.5 * end + 0.25 * (g > 0) + 0.2 * (e > 0) - 1.0 * bad
            - 0.4 * np.maximum(g - 1, 0) - 0.3 * np.maximum(e - 1, 0) - 0.4 * rep)


class Adam:
    def __init__(s, shape, lr):
        s.m = np.zeros(shape); s.v = np.zeros(shape); s.t = 0; s.lr = lr

    def step(s, x, g):
        s.t += 1; s.m = 0.9 * s.m + 0.1 * g; s.v = 0.999 * s.v + 0.001 * g * g
        x -= s.lr * (s.m / (1 - 0.9 ** s.t)) / (np.sqrt(s.v / (1 - 0.999 ** s.t)) + 1e-8)


def run(beta, iters=300, B=512, lr=0.002, vlr=0.1, epochs=4, nmb=4, clip=0.2,
        lam=0.95, adaptive=None, seed=0):
    rng = np.random.default_rng(seed)
    th = LOGREF.copy(); Vt = np.zeros((L, V + 1))
    opt, vopt = Adam(th.shape, lr), Adam(Vt.shape, vlr)
    pos = np.broadcast_to(np.arange(L), (B, L)); rows = np.arange(B)
    H = {k: [] for k in ("rm", "gold", "kl", "beta", "ent")}
    for it in range(iters):
        tk, mk, cx = sample(th, B, rng)
        pi = softmax(th)
        lp_old = np.log(pi[cx, tk])
        kl_tok = (lp_old - LOGREF[cx, tk]) * mk          # per-token log-ratio (k1)
        R, G = rm(tk, mk, cx), gold(tk, mk, cx)
        last = mk.sum(1) - 1
        rew = -beta * kl_tok; rew[rows, last] += R        # KL in every token, score at the end
        val = Vt[pos, cx] * mk
        adv = np.zeros((B, L)); gae = np.zeros(B)
        for t in reversed(range(L)):                      # GAE, gamma = 1
            vnext = np.where(t + 1 <= last, val[:, t + 1] if t + 1 < L else 0.0, 0.0)
            gae = np.where(mk[:, t], rew[:, t] + vnext - val[:, t] + lam * gae, 0.0)
            adv[:, t] = gae
        ret = adv + val
        an = (adv - adv[mk].mean()) / (adv[mk].std() + 1e-8) * mk
        for _ in range(epochs):
            for mb in np.array_split(rng.permutation(B), nmb):
                c, a, mm, A = cx[mb], tk[mb], mk[mb], an[mb]
                p = softmax(th)[c]
                ratio = np.exp(np.log(np.take_along_axis(p, a[..., None], -1)[..., 0]) - lp_old[mb])
                live = (ratio * A <= np.clip(ratio, 1 - clip, 1 + clip) * A) & mm
                coef = np.where(live, ratio * A, 0.0) / mm.sum()
                oh = np.zeros_like(p); np.put_along_axis(oh, a[..., None], 1, axis=-1)
                g = np.zeros_like(th); np.add.at(g, c.ravel(), (coef[..., None] * (oh - p)).reshape(-1, V))
                opt.step(th, -g)                           # ascend the clipped objective
                pm = pos[:len(mb)]
                gv = np.zeros_like(Vt)
                np.add.at(gv, (pm.ravel(), c.ravel()), (((Vt[pm, c] - ret[mb]) * mm) / mm.sum()).ravel())
                vopt.step(Vt, gv)
        kl = kl_tok.sum(1).mean()
        ent = -(pi[cx] * np.log(pi[cx])).sum(-1)
        for k, v in (("rm", R.mean()), ("gold", G.mean()), ("kl", kl), ("beta", beta),
                     ("ent", (ent * mk).sum() / mk.sum())):
            H[k].append(v)
        if adaptive:                                       # Ziegler et al. (2019)
            target, K = adaptive
            beta *= 1 + K * np.clip((kl - target) / target, -0.2, 0.2)
    return th, {k: np.array(v) for k, v in H.items()}


def text(tk, mk):
    return [" ".join(W[t] for t, m in zip(r, q) if m) for r, q in zip(tk, mk)]


def smooth(x, k=9):
    xp = np.r_[np.full(k // 2, x[0]), x, np.full(k // 2, x[-1])]
    return np.convolve(xp, np.ones(k) / k, mode="valid")


tk, mk, cx = sample(LOGREF, 100000, np.random.default_rng(1))
print(f"reference: RM {rm(tk, mk, cx).mean():.2f}  gold {gold(tk, mk, cx).mean():.2f}  words {mk.sum(1).mean():.1f}")
for s in text(tk[:5], mk[:5]):
    print("   ", s)
runs = {}
for b in (0.0, 0.05, 0.3):
    th, h = run(b)
    runs[b] = h
    tk, mk, cx = sample(th, 100000, np.random.default_rng(2))
    print(f"beta={b}: final RM {rm(tk,mk,cx).mean():.2f} gold {gold(tk,mk,cx).mean():.2f} "
          f"KL {h['kl'][-20:].mean():.2f} peak gold {smooth(h['gold']).max():.2f} at it {smooth(h['gold']).argmax()}")
    for s in text(tk[:5], mk[:5]):
        print("   ", s)

cols = {0.0: lm.CORAL, 0.05: lm.GOLD, 0.3: lm.ACCENT}
names = {0.0: r"$\beta=0$", 0.05: r"$\beta=0.05$", 0.3: r"$\beta=0.3$"}
fig, axs = lm.figure("wide", aspect=0.33, ncols=3, gridspec_kw=dict(wspace=0.38))
x = np.arange(300)
for k, ax, lab, ttl in zip(("rm", "gold", "kl"), axs,
                           ("reward-model score", "gold reward", "KL from reference (nats)"),
                           ("(a) what PPO optimises", "(b) what we wanted", "(c) how far it went")):
    for b in runs:
        y = runs[b][k]
        ax.plot(x, y, color=cols[b], lw=0.5, alpha=0.35)
        ax.plot(x, smooth(y), color=cols[b], lw=1.6)
    ax.set_xlabel("PPO iteration"); ax.set_title(ttl, loc="left", fontsize=8.5)
    ax.set_ylabel(lab); ax.set_xlim(0, 300); ax.spines["bottom"].set_bounds(0, 300)
    ax.set_xticks([0, 100, 200, 300])
for b, yy in zip(runs, (3.42, 2.6, 1.75)):
    axs[0].text(295, yy, names[b], color=cols[b], fontsize=7.3, va="top", ha="right")
axs[1].axhline(runs[0.3]["gold"][0], color="#BBBBBB", lw=0.7, ls=(0, (3, 2)), zorder=0)
axs[1].text(298, runs[0.3]["gold"][0] - 0.25, "reference", color="#888888", fontsize=7, ha="right", va="top")
lm.annotate(axs[1], "both rise at first", xy=(10, 1.0), xytext=(50, 2.1), color=lm.INK)
axs[1].set_ylim(-8, 2.7)
axs[2].set_yscale("symlog", linthresh=1.0)
axs[2].set_yticks([0, 1, 3, 10, 30]); axs[2].set_yticklabels(["0", "1", "3", "10", "30"])
axs[2].set_ylim(-0.05, 50)
lm.save(fig, __file__, "ch04_toyrun")

# ---- adaptive controller ----
th, ha = run(0.05, adaptive=(1.0, 0.1))
tk, mk, cx = sample(th, 100000, np.random.default_rng(2))
print(f"adaptive: final beta {ha['beta'][-1]:.3f}, KL {ha['kl'][-50:].mean():.2f}, gold {gold(tk,mk,cx).mean():.2f}")
fig, (a1, a2) = lm.figure("text", aspect=0.42, ncols=2, gridspec_kw=dict(wspace=0.45))
a1.plot(x, ha["beta"], color=lm.PURPLE)
a1.set_xlabel("PPO iteration"); a1.set_ylabel(r"$\beta$")
a1.set_title(r"(a) the controller turns $\beta$", loc="left", fontsize=8.5)
a1.set_xticks([0, 100, 200, 300]); a1.set_ylim(0, None)
a2.plot(x, ha["kl"], color=lm.PURPLE, lw=0.5, alpha=0.4)
a2.plot(x, smooth(ha["kl"]), color=lm.PURPLE)
a2.plot(x, runs[0.05]["kl"], color=lm.GOLD, lw=0.5, alpha=0.4)
a2.plot(x, smooth(runs[0.05]["kl"]), color=lm.GOLD)
a2.axhline(1.0, color=lm.INK, lw=0.7, ls=(0, (3, 2)))
a2.text(298, 0.75, "target", fontsize=7, va="top", ha="right")
a2.text(190, 9.5, "fixed\n" + r"$\beta=0.05$", color=lm.GOLD, fontsize=7.3,
        ha="left", va="top")
a2.text(120, 3.2, "adaptive", color=lm.PURPLE, fontsize=7.3, ha="left")
a2.set_xlabel("PPO iteration"); a2.set_ylabel("KL (nats)")
a2.set_title("(b) the KL it holds", loc="left", fontsize=8.5)
a2.set_xticks([0, 100, 200, 300])
lm.save(fig, __file__, "ch04_adaptive")
