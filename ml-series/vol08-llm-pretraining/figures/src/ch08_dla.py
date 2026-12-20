"""Chapter 8: direct logit attribution in the toy model.  The final stream is
an exact sum (token embedding + position + four head outputs), so the logit
of the correct next token splits exactly into six contributions.  We report
each contribution to the *centred* logit (logit minus the mean logit over the
vocabulary, which the softmax ignores), averaged over the first-copy and
second-copy positions of 2000 repeated random sequences, and over all
positions of 500 sequences of training-style (Markov + pasted) text."""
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
half, B = 16, 2000
Wc = p["Wu"] - p["Wu"].mean(1, keepdims=True)          # centred unembedding


def attribute(x):
    logits, c = tl.forward(p, x)
    Bn, Tn = x.shape
    y = x[:, 1:]                                         # correct next tokens
    parts = {"token\nembedding": p["E"][x],
             "position": np.broadcast_to(p["P"][:Tn], (Bn, Tn, tl.D))}
    for (l, r), out in c["out"].items():
        parts[f"head {l + 1}.{r + 1}"] = out
    contrib = {}
    for k, v in parts.items():
        lg = v[:, :-1] @ Wc                              # (B, T-1, V)
        contrib[k] = np.take_along_axis(lg, y[..., None], -1)[..., 0]
    total = sum(contrib.values())
    full = logits[:, :-1] - logits[:, :-1].mean(-1, keepdims=True)
    assert np.allclose(total, np.take_along_axis(full, y[..., None], -1)[..., 0], atol=1e-3)
    return contrib


contrib = attribute(tl.repeated_random(np.random.default_rng(21), B, half))
cm = attribute(tl.sample_batch(np.random.default_rng(22), B=500))
first = slice(0, half - 1); second = slice(half, 2 * half - 1)   # skip the boundary prediction
names = list(contrib)
m1 = np.array([contrib[k][:, first].mean() for k in names])
m2 = np.array([contrib[k][:, second].mean() for k in names])
m0 = np.array([cm[k].mean() for k in names])
for k, z, a, b in zip(names, m0, m1, m2):
    print(f"{k!r:22s} markov {z:6.2f} first {a:6.2f}  second {b:6.2f}")
print("total", m0.sum(), m1.sum(), m2.sum())

fig, ax = lm.figure("text", aspect=0.52)
yy = np.arange(len(names))[::-1]
h = 0.27
ax.barh(yy + h, m0, height=h, color=lm.GOLD)
ax.barh(yy, m1, height=h, color=lm.GRAY, alpha=0.75)
ax.barh(yy - h, m2, height=h, color=A)
ax.axvline(0, color="#777", lw=0.7)
ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("contribution to the correct token's (centred) logit")
ax.text(0.98, 0.70, "training-style text", color=lm.WARN, fontsize=8, ha="right", transform=ax.transAxes)
ax.text(0.98, 0.61, "repeated sequence, first copy", color="#666", fontsize=8, ha="right", transform=ax.transAxes)
ax.text(0.98, 0.52, "repeated sequence, second copy", color=A, fontsize=8, ha="right", transform=ax.transAxes)
ax.spines["left"].set_visible(False)
lm.save(fig, __file__, "ch08_dla")
