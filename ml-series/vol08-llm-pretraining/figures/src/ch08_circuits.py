"""Chapter 8: reading the toy model's weights directly, with no data.
(a) direct path E Wu against the true bigram log-probabilities of the
    Markov chain that generated the training text;
(b) the K-composed QK circuit of induction head 2.2: query token a against
    the token b *before* the key, scored through the previous-token head 1.1;
(c) the OV circuit of the two layer-2 heads: token attended to -> logits.
Every matrix is row-centred (subtracting a constant from a row of scores or
logits changes nothing after the softmax)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch08_toylib as tl

lm.setup(accent="4A235A")
A = lm.ACCENT
p, log, snaps = tl.load()
E, Wu = p["E"], p["Wu"]
ov = lambda l, r: p[f"Wv{l}{r}"] @ p[f"Wo{l}{r}"]
qk = lambda l, r: p[f"Wq{l}{r}"] @ p[f"Wk{l}{r}"].T
rc = lambda M: M - M.mean(1, keepdims=True)

direct = rc(E @ Wu)
logT = rc(np.log(tl.TRANS))
K = rc(E @ qk(1, 1) @ (E @ ov(0, 0)).T / np.sqrt(tl.DH))
O = rc(E @ (ov(1, 0) + ov(1, 1)) @ Wu)
print("corr", np.corrcoef(direct.ravel(), logT.ravel())[0, 1])
print("K diag argmax", np.mean(K.argmax(1) == np.arange(tl.V)), "O diag argmax", np.mean(O.argmax(1) == np.arange(tl.V)))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.42)
ax = fig.add_subplot(gs[0])
ax.scatter(logT.ravel(), direct.ravel(), s=3.5, color=A, alpha=0.45, lw=0)
r = np.corrcoef(direct.ravel(), logT.ravel())[0, 1]
ax.text(0.05, 0.95, f"correlation {r:.2f}", transform=ax.transAxes, fontsize=7.5, va="top")
ax.set_xlabel(r"true $\log p(b\,|\,a)$ (centred)", fontsize=8)
ax.set_ylabel(r"direct-path logit $(\mathbf{E}\mathbf{W}_U)_{ab}$", fontsize=8)
ax.set_title("(a) direct path = bigram table", fontsize=8.5, loc="left")
ax.tick_params(labelsize=7)
ax.set_box_aspect(1)

letters = [chr(ord("A") + i) for i in range(tl.V)]
for k, (M, title, xl, yl) in enumerate([
        (K, "(b) QK of head 2.2, via head 1.1", "token before the key", "query token"),
        (O, "(c) OV of the layer-2 heads", "output token (logit)", "token attended to")]):
    ax = fig.add_subplot(gs[k + 1])
    v = np.abs(M).max()
    im = ax.imshow(M, cmap=lm.cmap("diverging"), vmin=-v, vmax=v, interpolation="nearest")
    ax.set_xticks(range(0, tl.V, 4)); ax.set_yticks(range(0, tl.V, 4))
    ax.set_xticklabels(letters[::4], fontsize=6.5); ax.set_yticklabels(letters[::4], fontsize=6.5)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8, labelpad=1)
    ax.set_title(title, fontsize=8.5, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
lm.save(fig, __file__, "ch08_circuits")
