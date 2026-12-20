"""Chapter 8: linear probes on the toy model's residual stream.
For repeated random sequences (16 distinct tokens, then the same 16 again)
we collect the stream vector at every position after the embedding (layer 0),
after attention layer 1 and after attention layer 2, and train a softmax
(multinomial logistic) regression to read off three facts:
  * the current token,
  * the previous token (positions >= 1),
  * the next token, at second-copy positions (where it is knowable).
Probes are trained on 1200 sequences and tested on 500 others."""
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
half = 16


def collect(seed, B):
    x = tl.repeated_random(np.random.default_rng(seed), B, half)
    _, c = tl.forward(p, x)
    S = c["streams"]                                    # 3 x (B, T, D)
    T = 2 * half
    t_all = np.arange(1, T - 1)
    t_sec = np.arange(half, T - 1)
    tasks = {
        "current token": (t_all, x[:, t_all]),
        "previous token": (t_all, x[:, t_all - 1]),
        "next token\n(second copy)": (t_sec, x[:, t_sec + 1]),
    }
    out = {}
    for name, (ts, y) in tasks.items():
        out[name] = [(S[l][:, ts].reshape(-1, tl.D), y.reshape(-1)) for l in range(3)]
    return out


def fit_probe(X, y, steps=400, lr=0.05, wd=1e-4):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    W = np.zeros((X.shape[1], tl.V)); b = np.zeros(tl.V)
    m = [np.zeros_like(W), np.zeros_like(b)]; v = [np.zeros_like(W), np.zeros_like(b)]
    Y = np.eye(tl.V)[y]
    for t in range(1, steps + 1):
        z = X @ W + b; z -= z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(y)
        g = [X.T @ G + wd * W, G.sum(0)]
        for q, gg, mm, vv in zip([W, b], g, m, v):
            mm *= 0.9; mm += 0.1 * gg; vv *= 0.999; vv += 0.001 * gg * gg
            q -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    return lambda Xn: ((Xn - mu) / sd @ W + b).argmax(1)


tr, te = collect(1, 1200), collect(2, 500)
acc = {}
for name in tr:
    acc[name] = []
    for l in range(3):
        f = fit_probe(*tr[name][l])
        Xt, yt = te[name][l]
        acc[name].append((f(Xt) == yt).mean())
    print(name.replace("\n", " "), np.round(acc[name], 3))

fig, ax = lm.figure("text", aspect=0.55)
cols = {"current token": lm.GRAY, "previous token": lm.BLUE, "next token\n(second copy)": A}
xs = np.arange(3)
for name, a in acc.items():
    ax.plot(xs, a, "-o", color=cols[name], ms=5, lw=1.8)
ax.axhline(1 / tl.V, color=lm.GRAY, lw=0.7, ls=":")
ax.text(2.05, 1 / tl.V + 0.035, "chance (1/24)", fontsize=7.5, color=lm.GRAY, va="center")
ax.text(2.05, acc["current token"][2] + 0.025, "current token", color=lm.GRAY, fontsize=8, va="center")
ax.text(2.05, acc["previous token"][2] + 0.035, "previous token", color=lm.BLUE, fontsize=8, va="center")
ax.text(2.05, acc["next token\n(second copy)"][2] - 0.09, "next token\n(second copy)", color=A, fontsize=8, va="center")
ax.set_xticks(xs)
ax.set_xticklabels(["after embedding\n(layer 0)", "after attention\nlayer 1", "after attention\nlayer 2"], fontsize=8)
ax.set_xlim(-0.2, 2.65)
ax.set_ylim(0, 1.05)
ax.set_ylabel("probe accuracy (held out)")
lm.annotate(ax, "moved here\nby head 1.1", xy=(0.97, acc["previous token"][1]),
            xytext=(0.03, 0.84), color=lm.BLUE)
lm.annotate(ax, "written here by the\ninduction heads", xy=(1.97, acc["next token\n(second copy)"][2] - 0.03),
            xytext=(1.48, 0.20), color=A)
lm.save(fig, __file__, "ch08_probe")
