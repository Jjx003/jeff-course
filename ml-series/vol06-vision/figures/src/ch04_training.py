"""Chapter 4: degradation in miniature, and what trained residual blocks do.

A toy stand-in for He et al.'s CIFAR experiment: fully connected networks
(width 24, batch norm after every weight layer, ReLU, He initialisation)
classify a synthetic 3-arm spiral (900 points in 2-D). "Plain" nets stack
two-layer blocks BN-ReLU style; "residual" nets add the identity shortcut
around each block: relu(x + BN(W2 relu(BN(W1 x)))). Identical data, seeds,
optimiser (SGD, momentum 0.9, lr 0.02 cosine-decayed, weight decay 1e-4,
batch 128, 2000 steps). Everything is computed here; nothing is hand-drawn.

Outputs: ch04_degradation.pdf (training loss curves) and ch04_lesion.pdf
(delete-one-block experiment + relative size of residual branches).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

# ---------------------------------------------------------------- tiny framework
class Linear:
    def __init__(s, din, dout, rng, bias):
        s.W = rng.normal(0, np.sqrt(2.0 / din), (din, dout))
        s.b = np.zeros(dout) if bias else None
        s.params = [s.W] + ([s.b] if bias else [])
    def fwd(s, x):
        s.x = x; y = x @ s.W
        return y + s.b if s.b is not None else y
    def bwd(s, g):
        s.grads = [s.x.T @ g] + ([g.sum(0)] if s.b is not None else [])
        return g @ s.W.T

class BN:
    def __init__(s, d):
        s.g = np.ones(d); s.b = np.zeros(d); s.params = [s.g, s.b]
        s.rm = np.zeros(d); s.rv = np.ones(d); s.train = True
    def fwd(s, x):
        if s.train:
            mu, var = x.mean(0), x.var(0)
            s.rm = 0.9 * s.rm + 0.1 * mu; s.rv = 0.9 * s.rv + 0.1 * var
        else:
            mu, var = s.rm, s.rv
        s.istd = 1 / np.sqrt(var + 1e-5); s.xh = (x - mu) * s.istd
        return s.g * s.xh + s.b
    def bwd(s, gy):
        n = gy.shape[0]; s.grads = [(gy * s.xh).sum(0), gy.sum(0)]
        gx = gy * s.g
        return s.istd / n * (n * gx - gx.sum(0) - s.xh * (gx * s.xh).sum(0))

class ReLU:
    params = []
    def fwd(s, x): s.m = x > 0; return x * s.m
    def bwd(s, g): s.grads = []; return g * s.m

class Seq:
    def __init__(s, layers): s.layers = layers
    params = property(lambda s: [p for l in s.layers for p in l.params])
    grads = property(lambda s: [q for l in s.layers for q in l.grads])
    def fwd(s, x):
        for l in s.layers: x = l.fwd(x)
        return x
    def bwd(s, g):
        for l in reversed(s.layers): g = l.bwd(g)
        return g

class Block:
    def __init__(s, d, rng, residual):
        s.res = residual; s.skip = False
        s.branch = Seq([Linear(d, d, rng, False), BN(d), ReLU(), Linear(d, d, rng, False), BN(d)])
        s.out = ReLU()
    params = property(lambda s: s.branch.params)
    grads = property(lambda s: s.branch.grads)
    def fwd(s, x):
        if s.skip: return x
        s.x = x; s.f = s.branch.fwd(x)
        return s.out.fwd(x + s.f if s.res else s.f)
    def bwd(s, g):
        gz = s.out.bwd(g); gx = s.branch.bwd(gz)
        return gx + gz if s.res else gx

def make_net(nblocks, residual, seed, width=24):
    rng = np.random.default_rng(seed)
    blocks = [Block(width, rng, residual) for _ in range(nblocks)]
    net = Seq([Linear(2, width, rng, False), BN(width), ReLU()] + blocks + [Linear(width, 3, rng, True)])
    return net, blocks

def set_train(net, flag):
    for l in net.layers:
        for m in (l.branch.layers if isinstance(l, Block) else [l]):
            if isinstance(m, BN): m.train = flag

def xent(logits, y):
    z = logits - logits.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    n = len(y); loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    g = p.copy(); g[np.arange(n), y] -= 1
    return loss, g / n

def evaluate(net, X, Y):
    set_train(net, False); out = net.fwd(X); set_train(net, True)
    return xent(out, Y)[0], np.mean(out.argmax(1) != Y)

def train(net, X, Y, seed, iters=2000, bs=128, lr=0.02):
    rng = np.random.default_rng(seed); vel = [np.zeros_like(p) for p in net.params]; hist = []
    for it in range(iters + 1):
        if it % 20 == 0: hist.append((it,) + evaluate(net, X, Y))
        idx = rng.integers(0, len(Y), bs)
        _, g = xent(net.fwd(X[idx]), Y[idx]); net.bwd(g)
        cur = lr * 0.5 * (1 + np.cos(np.pi * it / iters))
        for p, q, v in zip(net.params, net.grads, vel):
            v *= 0.9; v += q + 1e-4 * p; p -= cur * v
    return np.array(hist)

def spirals(n, rng, k=3, noise=0.08, turns=2.0):
    X, Y = [], []
    for c in range(k):
        t = np.sqrt(rng.uniform(0, 1, n)) * turns * 2 * np.pi; r = t / (turns * 2 * np.pi)
        a = t + 2 * np.pi * c / k
        X.append(2 * np.c_[r * np.cos(a), r * np.sin(a)] + noise * rng.normal(size=(n, 2)) * r[:, None])
        Y.append(np.full(n, c))
    return np.vstack(X), np.concatenate(Y)

# ---------------------------------------------------------------- experiments
X, Y = spirals(300, np.random.default_rng(1))
DEPTHS = [8, 20, 44]                     # weight layers = 2 * blocks + 2
runs, nets = {}, {}
for res in (False, True):
    for D in DEPTHS:
        net, blocks = make_net((D - 2) // 2, res, seed=5)
        runs[(res, D)] = train(net, X, Y, seed=7)
        nets[(res, D)] = (net, blocks)
        h = runs[(res, D)]
        print(f"{'residual' if res else 'plain':8s} {D:2d} layers: final train loss {h[-1,1]:.3f}, error {100*h[-1,2]:.1f}%")

# ---------------------------------------------------------------- figure 1: degradation
cols = {8: "#C9A27E", 20: "#C0702A", 44: "#6E3A0E"}
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15), sharey=True)
for ax, res, title in zip(axes, (False, True), ("(a) plain networks", "(b) residual networks")):
    for D in DEPTHS:
        h = runs[(res, D)]
        sm = np.exp(np.convolve(np.log(h[:, 1]), np.ones(5) / 5, mode="valid"))
        ax.plot(h[2:-2, 0], sm, color=cols[D], lw=1.5)
        yend = sm[-1]
        ax.text(2040, yend, f"{D}", color=cols[D], fontsize=8, va="center")
    ax.set_yscale("log"); ax.set_ylim(0.012, 3.0); ax.set_xlim(0, 2000)
    ax.set_xticks([0, 1000, 2000]); ax.set_xlabel("training step")
    ax.set_title(title, loc="left", fontsize=8.5)
axes[0].set_ylabel("training loss")
axes[0].text(2040, 2.2, "layers", fontsize=7, color=lm.GRAY, va="center")
axes[0].axhline(np.log(3), color=lm.GRAY, lw=0.6, ls=(0, (2, 2)))
axes[0].text(420, np.log(3) * 1.3, "guessing ($\\ln 3$)", fontsize=7, color=lm.GRAY)
for ax in axes:
    ax.spines["right"].set_visible(False)
fig.subplots_adjust(wspace=0.22)
lm.save(fig, __file__, "ch04_degradation")

# ---------------------------------------------------------------- figure 2: lesion + branch size
def lesion(net, blocks):
    base = evaluate(net, X, Y)[1]; errs = []
    for b in blocks:
        b.skip = True; errs.append(evaluate(net, X, Y)[1]); b.skip = False
    return base, np.array(errs)

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                         gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.38))
ax = axes[0]
for (res, D), c, mk, lab in [((False, 20), lm.GRAY, "s", "plain, 20 layers"),
                             ((True, 20), lm.BLUE, "o", "residual, 20 layers"),
                             ((True, 44), lm.ACCENT, "o", "residual, 44 layers")]:
    base, errs = lesion(*nets[(res, D)])
    xs = (np.arange(len(errs)) + 0.5) / len(errs)
    ax.plot(xs, 100 * errs, mk, color=c, ms=3.4, mec="white", mew=0.4, zorder=3, label=lab)
    print(lab, "base err %.1f%%" % (100 * base), "lesioned: median %.1f%% max %.1f%%" % (100 * np.median(errs), 100 * errs.max()))
ax.axhline(100 * 2 / 3, color=lm.GRAY, lw=0.6, ls=(0, (2, 2)))
ax.legend(loc="upper right", bbox_to_anchor=(1.02, 0.66), fontsize=7, handletextpad=0.2,
          borderaxespad=0.1, labelspacing=0.3)
ax.set_xlim(0, 1); ax.set_ylim(-2, 95)
ax.set_xticks([0.05, 0.95]); ax.set_xticklabels(["first", "last"])
ax.set_xlabel("position of the deleted block")
ax.set_ylabel("training error after\ndeleting one block (%)")
ax.set_title("(a) delete one block", loc="left", fontsize=8.5)

ax = axes[1]
net, blocks = nets[(True, 44)]
set_train(net, False); net.fwd(X); set_train(net, True)
ratio = [np.linalg.norm(b.f) / np.linalg.norm(b.x) for b in blocks]
ax.bar(np.arange(1, len(ratio) + 1), ratio, color=lm.ACCENT, width=0.72)
ax.axhline(1, color=lm.GRAY, lw=0.6, ls=(0, (2, 2)))
ax.text(len(ratio) + 0.5, 1.04, "branch as big\nas its input", fontsize=7, color=lm.GRAY, ha="right", va="bottom")
ax.set_xlabel("block (44-layer residual net)"); ax.set_ylabel(r"$\Vert\mathcal{F}(\mathbf{x})\Vert\,/\,\Vert\mathbf{x}\Vert$")
ax.set_ylim(0, 1.45); ax.set_xlim(0.3, len(ratio) + 0.7); ax.set_xticks([1, 7, 14, 21])
ax.set_title("(b) size of each edit", loc="left", fontsize=8.5)
print("branch ratios:", np.round(ratio, 2))
lm.save(fig, __file__, "ch04_lesion")
