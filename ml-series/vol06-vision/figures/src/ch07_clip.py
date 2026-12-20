"""Chapter 7: a tiny CLIP trained in NumPy.

"Images" are 12x12 RGB pictures of a coloured shape (4 colours x 4 shapes),
drawn with random position, size, brightness and pixel noise. "Captions" are
short phrases such as "a photo of a red circle", encoded as bags of words.
Image encoder: MLP 432-64-16; text encoder: linear 14-16; both outputs are
normalised, and the symmetric contrastive loss with a learned temperature is
minimised with Adam (batches of 64). Four colour-shape combinations are NEVER
shown in training: red triangle, green cross, blue circle, gold square.
Zero-shot: classify an image by the most similar of the 16 prompts
"a photo of a <colour> <shape>".

ch07_clip_toy : (a) cosine similarities between six images and their six
                captions after training; (b) zero-shot accuracy against
                training step, for seen and never-seen combinations.
"""
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

lm.setup(accent="AF601A")

rng = np.random.default_rng(3)
R = 12
yy, xx = np.mgrid[0:R, 0:R] + 0.5
COLORS = {"red": (0.89, 0.25, 0.18), "green": (0.23, 0.65, 0.36),
          "blue": (0.18, 0.53, 0.67), "gold": (0.88, 0.65, 0.16)}
CN = list(COLORS)
SHAPES = ["circle", "square", "triangle", "cross"]


def mask(shape, cx, cy, s):
    dx, dy = xx - cx, yy - cy
    if shape == "circle":
        return (dx ** 2 + dy ** 2 <= s ** 2).astype(float)
    if shape == "square":
        return ((abs(dx) <= s * 0.85) & (abs(dy) <= s * 0.85)).astype(float)
    if shape == "triangle":
        return ((dy <= s * 0.8) & (dy >= -s) & (abs(dx) <= (dy + s) * 0.6)).astype(float)
    return (((abs(dx) <= s * 0.3) & (abs(dy) <= s)) | ((abs(dy) <= s * 0.3) & (abs(dx) <= s))).astype(float)


def render(c, sh, r):
    cx, cy = r.uniform(4.5, 7.5, 2); s = r.uniform(3.0, 4.2)
    m = mask(SHAPES[sh], cx, cy, s)[..., None]
    col = np.array(COLORS[CN[c]]) * r.uniform(0.85, 1.1)
    img = 0.96 * (1 - m) + m * col + 0.06 * r.normal(size=(R, R, 3))
    return np.clip(img, 0, 1)


VOCAB = ["a", "photo", "of", "small", "big", "the"] + CN + SHAPES
VID = {w: i for i, w in enumerate(VOCAB)}
TEMPLATES = ["a {c} {s}", "a photo of a {c} {s}", "the {c} {s}", "a small {c} {s}",
             "a big {c} {s}", "{c} {s}"]


def bow(txt):
    v = np.zeros(len(VOCAB))
    for w in txt.split():
        v[VID[w]] += 1
    return v


HELD = [(0, 2), (1, 3), (2, 0), (3, 1)]
SEEN = [(c, s) for c in range(4) for s in range(4) if (c, s) not in HELD]


def batch(n, r, pairs):
    ids = r.integers(0, len(pairs), n); P = [pairs[i] for i in ids]
    X = np.stack([render(c, s, r).ravel() for c, s in P])
    T = np.stack([bow(TEMPLATES[r.integers(len(TEMPLATES))].format(c=CN[c], s=SHAPES[s]))
                  for c, s in P])
    return X, T, P


D, H, DI = 16, 64, R * R * 3


def init(a, b):
    return rng.normal(size=(a, b)) * np.sqrt(2 / a)


params = [init(DI, H), np.zeros(H), init(H, D), init(len(VOCAB), D)]
logit_s = np.log(1 / 0.07)          # learned log inverse temperature


def enc_img(X, p):
    a = X @ p[0] + p[1]; h = np.maximum(a, 0); u = h @ p[2]
    nu = np.linalg.norm(u, axis=1, keepdims=True)
    return a, h, u, nu, u / nu


def enc_txt(T, p):
    v = T @ p[3]; nv = np.linalg.norm(v, axis=1, keepdims=True)
    return v, nv, v / nv


def loss_grad(X, T, p, s):
    a, h, u, nu, zi = enc_img(X, p); v, nv, zt = enc_txt(T, p)
    n = len(X); scale = np.exp(s)
    Lg = scale * zi @ zt.T

    def ce(M):
        M = M - M.max(1, keepdims=True); P = np.exp(M); P /= P.sum(1, keepdims=True)
        return -np.log(np.diag(P)).mean(), (P - np.eye(n)) / n
    l1, g1 = ce(Lg); l2, g2 = ce(Lg.T)
    G = (g1 + g2.T) / 2
    ds = (G * Lg).sum()
    dzi = scale * G @ zt; dzt = scale * G.T @ zi
    du = (dzi - (dzi * zi).sum(1, keepdims=True) * zi) / nu
    dv = (dzt - (dzt * zt).sum(1, keepdims=True) * zt) / nv
    d = du @ p[2].T * (a > 0)
    return (l1 + l2) / 2, [X.T @ d, d.sum(0), h.T @ du, T.T @ dv], ds


PROMPTS = np.stack([bow(f"a photo of a {CN[c]} {SHAPES[s]}") for c in range(4) for s in range(4)])
XS, _, PS = batch(400, np.random.default_rng(11), SEEN)
XH, _, PH = batch(400, np.random.default_rng(12), HELD)


def zeroshot(p, X, P):
    zt = enc_txt(PROMPTS, p)[2]; zi = enc_img(X, p)[4]
    return (np.argmax(zi @ zt.T, 1) == np.array([c * 4 + s for c, s in P])).mean()


m = [np.zeros_like(q) for q in params]; v = [np.zeros_like(q) for q in params]
ms = vs = 0.0; lr = 1e-3
steps, acc_seen, acc_held = [0], [zeroshot(params, XS, PS)], [zeroshot(params, XH, PH)]
NSTEP = 6000
for step in range(1, NSTEP + 1):
    X, T, _ = batch(64, rng, SEEN)
    loss, G, ds = loss_grad(X, T, params, logit_s)
    for k in range(4):
        m[k] = 0.9 * m[k] + 0.1 * G[k]; v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
        params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    ms = 0.9 * ms + 0.1 * ds; vs = 0.999 * vs + 0.001 * ds ** 2
    logit_s -= lr * (ms / (1 - 0.9 ** step)) / (np.sqrt(vs / (1 - 0.999 ** step)) + 1e-8)
    if step % 200 == 0:
        steps.append(step)
        acc_seen.append(zeroshot(params, XS, PS)); acc_held.append(zeroshot(params, XH, PH))
print("final temperature", 1 / np.exp(logit_s))
print("zero-shot seen", acc_seen[-1], "never seen", acc_held[-1])
print("held curve", np.round(acc_held, 2))

# ------------------------------------------------------------------ figure
FW, FH = lm.WIDTHS["text"], 2.6
fig = plt.figure(figsize=(FW, FH))
show = [(0, 0), (1, 1), (2, 3), (3, 2), (0, 1), (2, 2)]
caps = ["a red circle", "a green square", "a blue cross", "a gold triangle",
        "a red square", "a blue triangle"]
r = np.random.default_rng(21)
imgs = [render(c, s, r) for c, s in show]
Zi = enc_img(np.stack([im.ravel() for im in imgs]), params)[4]
Zt = enc_txt(np.stack([bow(c) for c in caps]), params)[2]
Sim = Zi @ Zt.T
print("similarity matrix\n", np.round(Sim, 2))
n = len(show)
x0, y0, cw = 0.25, 0.03, 0.057          # matrix origin (fig coords) and cell width
ch = cw * FW / FH
ax = fig.add_axes([x0, y0, cw * n, ch * n])
ax.imshow(Sim.T, cmap=lm.cmap(), vmin=-0.2, vmax=1.0)
for i in range(n):
    for j in range(n):
        ax.text(i, j, f"{Sim[i, j]:.2f}".replace("-0.", "\u22120.").replace("0.", "."),
                ha="center", va="center", fontsize=7.2,
                color="white" if Sim[i, j] > 0.55 else "#333333")
    ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc="none", ec=lm.INK, lw=1.0))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
for i, im in enumerate(imgs):
    a2 = fig.add_axes([x0 + i * cw + 0.006, y0 + n * ch + 0.02, cw - 0.012, ch - 0.012 * FW / FH])
    a2.imshow(im, interpolation="nearest"); a2.axis("off")
for j, c in enumerate(caps):
    fig.text(x0 - 0.01, y0 + (n - j - 0.5) * ch, c, ha="right", va="center", fontsize=7)
fig.text(0.0, 0.965, "(a) similarities after training", fontsize=8.5)

ax = fig.add_axes([0.70, 0.17, 0.29, 0.60])
ax.plot(steps, acc_seen, color=lm.BLUE, lw=1.4)
ax.plot(steps, acc_held, color=lm.ACCENT, lw=1.6)
ax.axhline(1 / 16, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(NSTEP, 1 / 16 + 0.03, "chance", ha="right", fontsize=7, color="#666A70")
ax.text(2400, 0.99, "seen pairs", color=lm.BLUE, fontsize=7.5, va="bottom")
ax.text(5900, acc_held[-1] - 0.25, "never-seen\npairs", color=lm.ACCENT, fontsize=7.5,
        ha="right", va="top")
ax.set_ylim(0, 1.08); ax.set_xlim(0, NSTEP)
ax.set_xticks([0, 3000, 6000]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7)
ax.set_xlabel("training step", fontsize=7.5, labelpad=1)
ax.set_ylabel("zero-shot accuracy", fontsize=7.5, labelpad=1)
fig.text(0.63, 0.965, "(b) zero-shot, 16 prompts", fontsize=8.5)
rr = np.random.default_rng(5)
for k, (c, s) in enumerate(HELD):
    a2 = fig.add_axes([0.72 + k * 0.068, 0.80, 0.055, 0.055 * FW / FH])
    a2.imshow(render(c, s, rr), interpolation="nearest"); a2.set_xticks([]); a2.set_yticks([])
    for sp in a2.spines.values():
        sp.set_visible(True); sp.set_color(lm.ACCENT); sp.set_linewidth(0.9)
lm.save(fig, __file__, "ch07_clip_toy")
