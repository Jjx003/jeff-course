"""Chapter 4 shared helpers (imported by the other ch04_*.py scripts).

* A synthetic stand-in for binarised handwritten digits: glyphs rendered
  from a dozen fonts, randomly rotated, sheared, scaled, shifted and
  thickened (seeded), downsampled to S x S and thresholded at 0.5.
  No real dataset is used anywhere in this chapter.
* MADE: a masked autoencoder for distribution estimation (one hidden ReLU
  layer plus a masked direct input->output connection), with hand-written
  backprop and Adam, enough to train an autoregressive model of the
  synthetic digits in a few seconds.
* RealNVP2D: a stack of 2-D affine coupling layers with small tanh MLPs,
  trained by exact maximum likelihood with hand-written backprop.

Running this file directly does nothing except a quick self-test.
"""
import os, sys, pathlib, logging
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # tiny matrices: threads only add overhead
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

S = 14                      # images are S x S binary
INKMAP = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#1E1420"])

for d in ["/usr/share/texmf/fonts/opentype/public/tex-gyre",
          "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre"]:
    p = pathlib.Path(d)
    if p.is_dir():
        for f in p.glob("texgyre*-regular.otf"):
            font_manager.fontManager.addfont(str(f))
        for f in p.glob("texgyre*-bold.otf"):
            font_manager.fontManager.addfont(str(f))
        break

FONTS = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif",
         "FreeSans", "FreeSerif", "TeX Gyre Heros", "TeX Gyre Pagella",
         "TeX Gyre Schola", "TeX Gyre Bonum", "TeX Gyre Termes", "TeX Gyre Adventor"]


def _glyph(ch, font, weight, R=6 * S):
    fig = Figure(figsize=(1, 1), dpi=R)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5, 0.5, ch, color="white", fontsize=64, family=font,
             weight=weight, ha="center", va="center")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, 0].astype(float) / 255


def make_digits(n, classes=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9), seed=0):
    """n synthetic binary digit images (n, S*S) with values in {0, 1}."""
    rng = np.random.default_rng(seed)
    R = 6 * S
    glyphs = {(c, f, w): _glyph(str(c), f, w)
              for c in classes for f in FONTS for w in ("normal", "bold")}
    X = np.empty((n, S * S)); y = np.empty(n, int)
    ctr = np.array([R / 2, R / 2])
    for i in range(n):
        c = classes[rng.integers(len(classes))]
        g = glyphs[(c, FONTS[rng.integers(len(FONTS))], ("normal", "bold")[rng.integers(2)])]
        th = np.deg2rad(rng.normal(0, 8)); sh = rng.normal(0, 0.12)
        sc = rng.uniform(0.95, 1.15)
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ \
            np.array([[1, sh], [0, 1]]) / sc
        off = ctr - A @ ctr + rng.normal(0, 2.5, 2)
        img = ndimage.affine_transform(g, A, offset=off, order=1)
        img = ndimage.grey_dilation(img, size=(3, 3) if rng.random() < 0.5 else (6, 6))
        img = img.reshape(S, 6, S, 6).mean(axis=(1, 3))
        X[i] = (img / max(img.max(), 1e-6) > 0.45).astype(float).ravel()
        y[i] = c
    return X, y


# ---------------------------------------------------------------- Adam
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999):
        self.p = params; self.lr = lr; self.b1 = b1; self.b2 = b2; self.t = 0
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]

    def step(self, grads):
        self.t += 1
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t); vh = v / (1 - self.b2 ** self.t)
            q -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))


# ---------------------------------------------------------------- MADE
def made_masks(D, H):
    """Input->hidden, hidden->output and direct input->output masks
    for the natural ordering 1..D (degrees as in Germain et al., 2015)."""
    m_in = np.arange(1, D + 1)
    m_hid = (np.arange(H) % (D - 1)) + 1          # degrees 1..D-1, cycled
    M1 = (m_hid[None, :] >= m_in[:, None]).astype(float)    # (D, H)
    M2 = (m_in[None, :] > m_hid[:, None]).astype(float)     # (H, D)
    Md = (m_in[None, :] > m_in[:, None]).astype(float)      # (D, D) strictly upper
    return M1, M2, Md


class MADE:
    """Binary autoregressive model: logits_d depend only on x_<d."""

    def __init__(self, D, H=600, seed=0):
        rng = np.random.default_rng(seed)
        self.rng = rng; self.D = D
        self.M1, self.M2, self.Md = made_masks(D, H)
        self.W1 = rng.normal(0, np.sqrt(2.0 / D), (D, H)); self.b1 = np.zeros(H)
        self.W2 = rng.normal(0, np.sqrt(1.0 / H), (H, D)); self.b2 = np.zeros(D)
        self.V = np.zeros((D, D))
        self.params = [self.W1, self.b1, self.W2, self.b2, self.V]

    def logits(self, X):
        a1 = X @ (self.W1 * self.M1) + self.b1
        h = np.maximum(a1, 0)
        return h @ (self.W2 * self.M2) + X @ (self.V * self.Md) + self.b2, h, a1

    def nll(self, X):
        a, _, _ = self.logits(X)
        return (np.logaddexp(0, a) - X * a).sum(1)

    def fit(self, X, epochs=40, batch=100, lr=1e-3):
        opt = Adam(self.params, lr=lr)
        n = len(X)
        for ep in range(epochs):
            perm = self.rng.permutation(n)
            for k in range(0, n, batch):
                xb = X[perm[k:k + batch]]; B = len(xb)
                a, h, a1 = self.logits(xb)
                da = (sigmoid(a) - xb) / B
                gW2 = (h.T @ da) * self.M2; gb2 = da.sum(0)
                gV = (xb.T @ da) * self.Md
                dh = da @ (self.W2 * self.M2).T * (a1 > 0)
                gW1 = (xb.T @ dh) * self.M1; gb1 = dh.sum(0)
                opt.step([gW1, gb1, gW2, gb2, gV])
        return self

    def sample(self, n, seed=1, snapshots=()):
        """Generate n images pixel by pixel; return final images and the
        partial images after the pixel counts listed in `snapshots`."""
        rng = np.random.default_rng(seed)
        X = np.zeros((n, self.D)); snaps = {}
        for d in range(self.D):
            if d in snapshots:
                snaps[d] = X.copy()
            a, _, _ = self.logits(X)
            X[:, d] = (rng.random(n) < sigmoid(a[:, d])).astype(float)
        snaps[self.D] = X.copy()
        return X, snaps


# ---------------------------------------------------------------- RealNVP
class MLP:
    """1 -> H -> H -> 2 tanh MLP, outputs (s_raw, t)."""

    def __init__(self, rng, H=64):
        self.W = [rng.normal(0, 1.0, (1, H)), np.zeros(H),
                  rng.normal(0, 1 / np.sqrt(H), (H, H)), np.zeros(H),
                  rng.normal(0, 0.01, (H, 2)), np.zeros(2)]

    def forward(self, a):
        W1, b1, W2, b2, W3, b3 = self.W
        h1 = np.tanh(a @ W1 + b1); h2 = np.tanh(h1 @ W2 + b2)
        return h2 @ W3 + b3, (a, h1, h2)

    def backward(self, dout, cache):
        W1, b1, W2, b2, W3, b3 = self.W
        a, h1, h2 = cache
        gW3 = h2.T @ dout; gb3 = dout.sum(0)
        d2 = dout @ W3.T * (1 - h2 ** 2)
        gW2 = h1.T @ d2; gb2 = d2.sum(0)
        d1 = d2 @ W2.T * (1 - h1 ** 2)
        gW1 = a.T @ d1; gb1 = d1.sum(0)
        return d1 @ W1.T, [gW1, gb1, gW2, gb2, gW3, gb3]


class RealNVP2D:
    """f: x -> z as a stack of affine couplings.  Layer k keeps coordinate
    a = k % 2 fixed and updates b = 1 - a:
        z_b = x_b * exp(s(x_a)) + t(x_a),   s = SMAX * tanh(s_raw / SMAX).
    """
    SMAX = 2.0

    def __init__(self, K=8, H=64, seed=0):
        rng = np.random.default_rng(seed)
        self.rng = rng; self.K = K
        self.nets = [MLP(rng, H) for _ in range(K)]

    def _s(self, sraw):
        return self.SMAX * np.tanh(sraw / self.SMAX)

    def forward(self, X, keep=False):
        """Return z = f(x), total log|det J_f| per point, caches/intermediates."""
        Z = X.copy(); logdet = np.zeros(len(X)); caches = []; inter = [Z.copy()]
        for k, net in enumerate(self.nets):
            a, b = k % 2, 1 - k % 2
            out, cache = net.forward(Z[:, [a]])
            s = self._s(out[:, 0]); t = out[:, 1]
            xb = Z[:, b].copy()
            Z[:, b] = xb * np.exp(s) + t
            logdet += s
            caches.append((cache, out[:, 0], s, xb))
            if keep:
                inter.append(Z.copy())
        return Z, logdet, caches, inter

    def inverse(self, Z, keep=False):
        X = Z.copy(); inter = [X.copy()]
        for k in reversed(range(self.K)):
            a, b = k % 2, 1 - k % 2
            out, _ = self.nets[k].forward(X[:, [a]])
            s = self._s(out[:, 0]); t = out[:, 1]
            X[:, b] = (X[:, b] - t) * np.exp(-s)
            if keep:
                inter.append(X.copy())
        return X, inter

    def logp(self, X):
        Z, logdet, _, _ = self.forward(X)
        return -0.5 * (Z ** 2).sum(1) - np.log(2 * np.pi) + logdet

    def loss_and_grads(self, X, use_logdet=True):
        B = len(X)
        Z, logdet, caches, _ = self.forward(X)
        nll = 0.5 * (Z ** 2).sum(1) + np.log(2 * np.pi) - (logdet if use_logdet else 0)
        g = Z / B                                   # dL/dz
        grads = []
        for k in reversed(range(self.K)):
            a, b = k % 2, 1 - k % 2
            cache, sraw, s, xb = caches[k]
            gb = g[:, b]
            dxb = gb * np.exp(s)
            ds = gb * xb * np.exp(s) - (1.0 / B if use_logdet else 0.0)
            dt = gb
            dsraw = ds * (1 - np.tanh(sraw / self.SMAX) ** 2)
            dx_a, gw = self.nets[k].backward(np.stack([dsraw, dt], 1), cache)
            g = g.copy()
            g[:, b] = dxb
            g[:, a] = g[:, a] + dx_a[:, 0]
            grads = gw + grads
        return nll.mean(), grads

    def params(self):
        return [w for net in self.nets for w in net.W]

    def fit(self, sampler, steps=3000, batch=512, lr=2e-3, use_logdet=True,
            eval_X=None, eval_every=50):
        opt = Adam(self.params(), lr=lr)
        hist = []
        for it in range(steps + 1):
            if eval_X is not None and it % eval_every == 0:
                hist.append((it, -self.logp(eval_X).mean()))
            if it == steps:
                break
            opt.lr = lr * (0.1 + 0.45 * (1 + np.cos(np.pi * it / steps)))  # cosine decay
            _, g = self.loss_and_grads(sampler(batch), use_logdet)
            opt.step(g)
        return np.array(hist)


def two_moons(n, rng, noise=0.06):
    """Two interleaving half-circles, centred and scaled to roughly unit spread."""
    k = rng.random(n) < 0.5
    th = rng.uniform(0, np.pi, n)
    x = np.where(k, np.cos(th), 1 - np.cos(th))
    y = np.where(k, np.sin(th), 0.5 - np.sin(th))
    P = np.stack([x, y], 1) + rng.normal(0, noise, (n, 2))
    return (P - np.array([0.5, 0.25])) * np.array([1.6, 2.2])


def show(ax, img, edge="#c8c8c8"):
    ax.imshow(img.reshape(S, S), cmap=INKMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(edge); s.set_linewidth(0.5)


def tile(imgs, nrow, ncol, pad=1, fill=0.0):
    out = np.full((nrow * (S + pad) - pad, ncol * (S + pad) - pad), np.nan)
    for i in range(nrow):
        for j in range(ncol):
            out[i * (S + pad):i * (S + pad) + S, j * (S + pad):j * (S + pad) + S] = \
                imgs[i * ncol + j].reshape(S, S)
    return out


if __name__ == "__main__":
    pass
