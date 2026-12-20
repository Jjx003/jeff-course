"""Chapter 5: shape versus texture in the toy world (after Geirhos et al., 2019).

Four classes, each a silhouette filled with its own texture:
  0 disk + stripes, 1 square + checks, 2 triangle + dots, 3 plus + zigzag.
"Standard" network: trained on exactly those pairings, so shape and texture are
equally good cues.  "Texture-randomised" network (a stand-in for training on
Stylized-ImageNet): same silhouettes and labels, but each image's texture is
drawn at random from eight textures, unrelated to the class.
Both are tested on cue-conflict images (the silhouette of one class filled with
the texture of another) and we count how often each network's answer follows
the shape and how often the texture.  Output: ch05_texture.pdf.
"""
import os, sys, pathlib
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
sys.path.insert(0, str(HERE))
import numpy as np
import ch05_toynet as T
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")
ACC = lm.ACCENT
TX = T.TEXTURES
POOL = TX + ["vstripes", "grid", "diag", "noise"]
SHP = ["disk", "square", "triangle", "plus"]

rng = np.random.default_rng(20)
n = 4000
s = rng.integers(0, 4, n)
X_std = T.render_textured(s, [TX[k] for k in s], rng)
X_rnd = T.render_textured(s, [POOL[k] for k in rng.integers(0, len(POOL), n)], rng)
m = 1000
si = rng.integers(0, 4, m)
ti = (si + rng.integers(1, 4, m)) % 4                 # a texture from a different class
X_conf = T.render_textured(si, [TX[k] for k in ti], rng)
X_same = T.render_textured(si, [TX[k] for k in si], rng)


def build():
    out = []
    for X in (X_std, X_rnd):
        net = T.TinyCNN(seed=4)
        T.train(net, X, s, steps=800, seed=4)
        out.append(net.p)
    return out


params = T.cached("texture", build)
nets = []
stats = []
for name, p in zip(["standard", "texture-randomised"], params):
    net = T.TinyCNN(seed=4); net.p = p; nets.append(net)
    acc = (net.predict(X_same).argmax(1) == si).mean()
    pc = net.predict(X_conf).argmax(1)
    sh, tx = (pc == si).mean(), (pc == ti).mean()
    stats.append((sh, tx, 1 - sh - tx))
    print(f"{name}: accuracy on normal images {acc:.3f}; cue conflict: shape {sh:.3f}, texture {tx:.3f}, "
          f"other {1 - sh - tx:.3f}; shape bias {sh / (sh + tx):.2f}")

W, H = lm.WIDTHS["wide"], 1.95
fig = plt.figure(figsize=(W, H))
def axin(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def gimg(ax, img, title=None, col=None, fs=7):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=fs, pad=2.0, color=col or lm.INK, linespacing=0.95)


sz = 0.58
# (a) the four training classes (standard) and texture-randomised examples
for c in range(4):
    k = np.where(s == c)[0][0]
    gimg(axin(c * (sz + 0.05), 0.95, sz, sz), X_std[k, 0], f"{SHP[c]}\n+ {TX[c]}")
    gimg(axin(c * (sz + 0.05), 0.12, sz, sz), X_rnd[k, 0], f"{SHP[c]}\n+ random")
fig.text(0, 1.82 / H, "(a) standard training set", fontsize=7.5, va="bottom")
fig.text(0, 0.99 / H - 0.29, "", fontsize=7.5)
fig.text(0, 0.72 / H + 0.005, "texture-randomised training set", fontsize=7.5, va="bottom")
# (b) cue-conflict examples with the standard network's answer
x0 = 2.62
probe = []
for c in range(4):
    k = np.where((si == c) & (ti == (c + 1) % 4))[0][0]
    probe.append(k)
for j, k in enumerate(probe):
    ax = axin(x0 + (j % 2) * (sz + 0.06), 0.95 - (j // 2) * (sz + 0.25), sz, sz)
    p0 = nets[0].predict(X_conf[k:k + 1]).argmax(1)[0]
    p1 = nets[1].predict(X_conf[k:k + 1]).argmax(1)[0]
    gimg(ax, X_conf[k, 0], f"{SHP[si[k]]} + {TX[ti[k]]}")
    def tag(p):
        return ("shape", ACC) if p == si[k] else (("texture", lm.CORAL) if p == ti[k] else ("other", lm.GRAY))
    t0, c0 = tag(p0); t1, c1 = tag(p1)
    ax.text(0.5, -0.06, f"std: {t0}", transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=c0)
    ax.text(0.5, -0.24, f"rand: {t1}", transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=c1)
fig.text(x0 / W, 1.82 / H, "(b) cue-conflict tests", fontsize=7.5, va="bottom")
# (c) decisions
ax = axin(4.75, 0.42, 1.55, 1.1)
names = ["standard", "texture-\nrandomised"]
for r, (sh, tx, ot) in enumerate(stats):
    ax.barh(r, sh, color=ACC, height=0.55)
    ax.barh(r, tx, left=sh, color=lm.CORAL, height=0.55)
    ax.barh(r, ot, left=sh + tx, color="#D5D7DB", height=0.55)
    if sh > 0.12:
        ax.text(sh / 2, r, f"{sh:.0%}", ha="center", va="center", fontsize=7, color="white")
    if tx > 0.12:
        ax.text(sh + tx / 2, r, f"{tx:.0%}", ha="center", va="center", fontsize=7, color="white")
ax.set_yticks([0, 1]); ax.set_yticklabels(names, fontsize=7)
ax.set_ylim(1.5, -0.75); ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"], fontsize=7)
ax.tick_params(axis="y", length=0)
ax.text(0.0, -0.5, "follows shape", color=ACC, fontsize=7, va="center")
ax.text(0.62, -0.5, "texture", color=lm.CORAL, fontsize=7, va="center")
fig.text(4.0 / W, 1.82 / H, "(c) answers on cue-conflict images", fontsize=7.5, va="bottom")
lm.save(fig, __file__, "ch05_texture")
