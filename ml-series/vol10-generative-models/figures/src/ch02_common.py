"""Chapter 2 shared helpers (imported by the other ch02_*.py scripts).

* A synthetic stand-in for handwritten digits: glyphs rendered from a dozen
  fonts, then randomly rotated, sheared, scaled, shifted and thickened with
  scipy.ndimage (seeded, so every run gives the same dataset).  No real
  dataset is used anywhere in this chapter.
* A tiny NumPy multilayer perceptron with hand-written backprop and Adam,
  enough to train the autoencoders and variational autoencoders of the
  chapter in a few seconds on a CPU.

Running this file directly does nothing except a quick self-test.
"""
import sys, pathlib, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

S = 20                      # images are S x S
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


def _glyph(ch, font, weight, R=4 * S):
    fig = Figure(figsize=(1, 1), dpi=R)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5, 0.5, ch, color="white", fontsize=64, family=font,
             weight=weight, ha="center", va="center")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, 0].astype(float) / 255


def make_digits(n, classes=(0, 1, 2, 3, 4, 7), seed=0):
    """n synthetic digit images (n, S*S) in [0, 1] and their labels."""
    rng = np.random.default_rng(seed)
    glyphs = {(c, f, w): _glyph(str(c), f, w)
              for c in classes for f in FONTS for w in ("normal", "bold")}
    R = 4 * S
    X = np.empty((n, S * S)); y = np.empty(n, int)
    ctr = np.array([R / 2, R / 2])
    for i in range(n):
        c = classes[rng.integers(len(classes))]
        g = glyphs[(c, FONTS[rng.integers(len(FONTS))], ("normal", "bold")[rng.integers(2)])]
        th = np.deg2rad(rng.normal(0, 9)); sh = rng.normal(0, 0.15)
        sc = rng.uniform(0.85, 1.12)
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ \
            np.array([[1, sh], [0, 1]]) / sc
        off = ctr - A @ ctr + rng.normal(0, 2.0, 2)
        img = ndimage.affine_transform(g, A, offset=off, order=1)
        if rng.random() < 0.4:
            img = ndimage.grey_dilation(img, size=(3, 3))
        img = img.reshape(S, 4, S, 4).mean(axis=(1, 3))
        X[i] = np.clip(img / max(img.max(), 1e-6), 0, 1).ravel()
        y[i] = c
    return X, y


# ---------------------------------------------------------------- tiny MLP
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


def init_layer(rng, n_in, n_out):
    return [rng.normal(0, np.sqrt(2.0 / (n_in + n_out)), (n_in, n_out)), np.zeros(n_out)]


def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))


class VAE:
    """Encoder D -> H -> (mu, logvar) in R^d; decoder d -> H -> D (sigmoid).

    Bernoulli likelihood (binary cross-entropy summed over pixels).
    beta weights the KL term.  deterministic=True gives a plain autoencoder
    (code = mu, no noise, no KL).
    """

    def __init__(self, D, d=2, H=200, seed=0, deterministic=False):
        rng = np.random.default_rng(seed)
        self.rng = rng; self.det = deterministic; self.d = d
        self.W = (init_layer(rng, D, H) + init_layer(rng, H, d) + init_layer(rng, H, d)
                  + init_layer(rng, d, H) + init_layer(rng, H, D))

    def encode(self, X):
        W1, b1, Wm, bm, Wv, bv = self.W[:6]
        h = np.tanh(X @ W1 + b1)
        return h @ Wm + bm, h @ Wv + bv, h

    def decode(self, Z):
        W3, b3, W4, b4 = self.W[6:]
        h = np.tanh(Z @ W3 + b3)
        return sigmoid(h @ W4 + b4), h

    def loss_and_grads(self, X, beta=1.0):
        W1, b1, Wm, bm, Wv, bv, W3, b3, W4, b4 = self.W
        B = X.shape[0]
        mu, lv, h1 = self.encode(X)
        if self.det:
            eps = 0.0; z = mu; lv = np.zeros_like(mu)
        else:
            eps = self.rng.standard_normal(mu.shape)
            z = mu + np.exp(0.5 * lv) * eps
        h2 = np.tanh(z @ W3 + b3)
        a = h2 @ W4 + b4
        xr = sigmoid(a)
        # Bernoulli negative log-likelihood, stable form
        rec = (np.logaddexp(0, a) - X * a).sum(1)
        kl = 0.5 * (mu ** 2 + np.exp(lv) - 1 - lv).sum(1)
        if self.det:
            kl = np.zeros(B)
        loss = (rec + beta * kl).mean()
        # backward
        da = (xr - X) / B
        gW4 = h2.T @ da; gb4 = da.sum(0)
        dh2 = da @ W4.T * (1 - h2 ** 2)
        gW3 = z.T @ dh2; gb3 = dh2.sum(0)
        dz = dh2 @ W3.T
        if self.det:
            dmu = dz; dlv = np.zeros_like(mu)
        else:
            dmu = dz + beta * mu / B
            dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + beta * 0.5 * (np.exp(lv) - 1) / B
        gWm = h1.T @ dmu; gbm = dmu.sum(0)
        gWv = h1.T @ dlv; gbv = dlv.sum(0)
        dh1 = (dmu @ Wm.T + dlv @ Wv.T) * (1 - h1 ** 2)
        gW1 = X.T @ dh1; gb1 = dh1.sum(0)
        return loss, rec.mean(), kl.mean(), [gW1, gb1, gWm, gbm, gWv, gbv, gW3, gb3, gW4, gb4]

    def fit(self, X, epochs=60, batch=100, lr=2e-3, beta=1.0, log_every=1, Xval=None,
            beta_warmup=0):
        opt = Adam(self.W, lr=lr)
        hist = []
        n = X.shape[0]
        for ep in range(epochs):
            perm = self.rng.permutation(n)
            b = beta if beta_warmup == 0 else beta * min(1.0, (ep + 1) / beta_warmup)
            tot = np.zeros(3); cnt = 0
            for k in range(0, n, batch):
                xb = X[perm[k:k + batch]]
                L, r, q, g = self.loss_and_grads(xb, beta=b)
                opt.step(g)
                tot += np.array([L, r, q]) * len(xb); cnt += len(xb)
            if ep % log_every == 0 or ep == epochs - 1:
                row = [ep + 1, *(tot / cnt)]
                if Xval is not None:
                    row += list(self.evaluate(Xval))
                hist.append(row)
        return np.array(hist)

    def evaluate(self, X, beta=1.0):
        """Mean reconstruction NLL and KL (one noise sample) on X."""
        mu, lv, _ = self.encode(X)
        if self.det:
            z = mu; kl = np.zeros(len(X))
        else:
            z = mu + np.exp(0.5 * lv) * self.rng.standard_normal(mu.shape)
            kl = 0.5 * (mu ** 2 + np.exp(lv) - 1 - lv).sum(1)
        W3, b3, W4, b4 = self.W[6:]
        a = np.tanh(z @ W3 + b3) @ W4 + b4
        rec = (np.logaddexp(0, a) - X * a).sum(1)
        return rec.mean(), kl.mean()


def show(ax, img, edge="#c8c8c8"):
    ax.imshow(img.reshape(S, S), cmap=INKMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(edge); s.set_linewidth(0.5)


def tile(imgs, nrow, ncol, pad=1):
    """Arrange images (nrow*ncol, S*S) into one big array with white gaps."""
    out = np.zeros((nrow * (S + pad) - pad, ncol * (S + pad) - pad))
    for i in range(nrow):
        for j in range(ncol):
            out[i * (S + pad):i * (S + pad) + S, j * (S + pad):j * (S + pad) + S] = \
                imgs[i * ncol + j].reshape(S, S)
    return out


if __name__ == "__main__":
    X, y = make_digits(50, seed=1)
    print("self-test:", X.shape, X.min(), X.max(), np.bincount(y))
