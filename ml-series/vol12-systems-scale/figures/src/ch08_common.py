"""Chapter 8 shared helpers (imported by the other ch08_*.py scripts).

* make_digits: a synthetic stand-in for handwritten digits.  The ten glyphs
  0-9 are rendered from a dozen fonts, then randomly rotated, sheared,
  scaled, shifted and thickened with scipy.ndimage, and averaged down to
  14 x 14 pixels.  Seeded, so every run gives the same dataset.  No real
  dataset is used anywhere in this chapter.
* MLP: a small NumPy multilayer perceptron (ReLU hidden layers, softmax
  output) with hand-written backprop, Adam, optional pruning masks and
  soft (distillation) targets at a temperature T.

Running this file directly only runs a quick self-test.
"""
import sys, pathlib, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy import ndimage

S = 14                      # images are S x S
UP = 6                      # glyphs are rendered at UP*S and averaged down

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


def _glyph(ch, font, weight, R=UP * S):
    fig = Figure(figsize=(1, 1), dpi=R)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5, 0.5, ch, color="white", fontsize=60, family=font,
             weight=weight, ha="center", va="center")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, 0].astype(float) / 255


_GLYPHS = {}


def make_digits(n, seed=0, classes=tuple(range(10))):
    """n synthetic digit images (n, S*S) in [0, 1] and integer labels."""
    rng = np.random.default_rng(seed)
    R = UP * S
    for c in classes:
        for f in FONTS:
            for w in ("normal", "bold"):
                if (c, f, w) not in _GLYPHS:
                    _GLYPHS[(c, f, w)] = _glyph(str(c), f, w)
    X = np.empty((n, S * S))
    y = np.empty(n, int)
    ctr = np.array([R / 2, R / 2])
    for i in range(n):
        c = classes[rng.integers(len(classes))]
        g = _GLYPHS[(c, FONTS[rng.integers(len(FONTS))], ("normal", "bold")[rng.integers(2)])]
        th = np.deg2rad(rng.normal(0, 12))
        sh = rng.normal(0, 0.2)
        sc = rng.uniform(0.8, 1.15)
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ \
            np.array([[1, sh], [0, 1]]) / sc
        off = ctr - A @ ctr + rng.normal(0, 3.0, 2)
        img = ndimage.affine_transform(g, A, offset=off, order=1)
        if rng.random() < 0.4:
            img = ndimage.grey_dilation(img, size=(5, 5))
        img = img.reshape(S, UP, S, UP).mean(axis=(1, 3))
        img = img / max(img.max(), 1e-6) + rng.normal(0, 0.08, img.shape)
        X[i] = np.clip(img, 0, 1).ravel()
        y[i] = c
    return X, y


def one_hot(y, K):
    Y = np.zeros((len(y), K))
    Y[np.arange(len(y)), y] = 1
    return Y


def softmax(Z, T=1.0):
    Z = Z / T
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class MLP:
    """ReLU MLP. sizes = [D, H1, ..., K]. Optional masks (same shape as W)."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.masks = [np.ones_like(W) for W in self.W]

    # ---- state helpers
    def get(self):
        return [W.copy() for W in self.W], [b.copy() for b in self.b]

    def set(self, state):
        self.W = [W.copy() for W in state[0]]
        self.b = [b.copy() for b in state[1]]
        self.apply_masks()

    def apply_masks(self):
        self.W = [W * M for W, M in zip(self.W, self.masks)]

    def n_params(self):
        return sum(int(M.sum()) for M in self.masks)

    # ---- forward / backward
    def logits(self, X):
        H = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            H = H @ W + b
            if i < len(self.W) - 1:
                H = np.maximum(H, 0)
        return H

    def _forward(self, X):
        hs = [X]
        H = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            H = H @ W + b
            if i < len(self.W) - 1:
                H = np.maximum(H, 0)
            hs.append(H)
        return hs

    def grads(self, X, Q, T=1.0):
        """Loss T^2 * CE(Q, softmax(z/T)), averaged; returns (loss, gW, gb)."""
        hs = self._forward(X)
        Z = hs[-1]
        P = softmax(Z, T)
        loss = -T * T * np.mean(np.sum(Q * np.log(P + 1e-12), axis=1))
        G = T * (P - Q) / len(X)            # d loss / d logits
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ G
            gb[i] = G.sum(axis=0)
            if i > 0:
                G = (G @ self.W[i].T) * (hs[i] > 0)
        return loss, gW, gb

    def accuracy(self, X, y):
        return float(np.mean(self.logits(X).argmax(axis=1) == y))

    def fit(self, X, Q, epochs=20, batch=64, lr=1e-3, T=1.0, seed=0, wd=0.0):
        """Adam on soft or one-hot targets Q (rows sum to 1)."""
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        nW = len(self.W)
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s:s + batch]
                _, gW, gb = self.grads(X[j], Q[j], T)
                gW = [g * M for g, M in zip(gW, self.masks)]
                gs = gW + gb
                t += 1
                params = self.W + self.b
                for k, (p, g) in enumerate(zip(params, gs)):
                    if wd and k < nW:
                        g = g + wd * p
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)
                self.apply_masks()
        return self


def magnitude_masks(net, frac_keep, per_layer=None):
    """Layer-wise magnitude pruning: in each layer, keep the fraction
    frac_keep of the weights that are still alive (largest |w| first).

    per_layer (a list of fractions) overrides frac_keep layer by layer.
    Already-pruned weights stay pruned."""
    masks = []
    for i, (W, M) in enumerate(zip(net.W, net.masks)):
        f = per_layer[i] if per_layer is not None else frac_keep
        a = np.abs(W[M > 0])
        k = int(round(f * a.size))
        if k >= a.size:
            masks.append(M.copy())
            continue
        thr = np.sort(a)[::-1][k - 1] if k > 0 else np.inf
        masks.append(((np.abs(W) >= thr) & (M > 0)).astype(float))
    return masks


if __name__ == "__main__":
    import time
    t0 = time.time()
    X, y = make_digits(2000, seed=1)
    Xt, yt = make_digits(1000, seed=2)
    net = MLP([S * S, 100, 10], seed=0).fit(X, one_hot(y, 10), epochs=10)
    print("self-test: accuracy", net.accuracy(Xt, yt), f"({time.time() - t0:.1f}s)")
