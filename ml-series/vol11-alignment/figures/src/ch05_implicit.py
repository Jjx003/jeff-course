"""Ch 5: a DPO-trained policy is secretly a reward model.

Three prompts, each with K = 12 possible responses, its own pi_ref
(Dirichlet, seeded) and its own hidden true rewards r* (the prompts are
given different average rewards on purpose). For each prompt, 1,500
comparisons are drawn (pairs from pi_ref, Bradley--Terry labels from r*)
and a tabular policy is trained with DPO (beta = 0.5) to convergence.
The implicit reward of each response is  beta log pi_theta / pi_ref.
(a) implicit vs true reward: three parallel lines, one per prompt;
(b) after subtracting each prompt's mean, one line of slope 1.
Marker area is proportional to pi_ref (how often the response was seen).
All numbers synthetic.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(11)
K, beta, N = 12, 0.5, 1500
sig = lambda t: 1 / (1 + np.exp(-t))


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def train(ref, rstar):
    lref = np.log(ref)
    P = sig(rstar[:, None] - rstar[None, :])
    i = rng.choice(K, N, p=ref); j = rng.choice(K, N, p=ref)
    win = rng.random(N) < P[i, j]
    W = np.zeros((K, K))
    np.add.at(W, (np.where(win, i, j), np.where(win, j, i)), 1.0 / N)
    z = lref.copy()
    for _ in range(20000):
        p = softmax(z); h = np.log(p) - lref
        G = W * (1 - sig(beta * (h[:, None] - h[None, :]))) * beta
        gh = G.sum(1) - G.sum(0)
        z += 3.0 * (gh - p * gh.sum())
    return beta * (np.log(softmax(z)) - lref)


cols = [lm.ACCENT, lm.CORAL, lm.GREEN]
names = ["prompt 1", "prompt 2", "prompt 3"]
offsets = [1.7, -1.3, 0.2]
fig, axes = lm.figure("wide", aspect=0.40, ncols=2, gridspec_kw=dict(wspace=0.3))
res = []
for c, nm, off in zip(cols, names, offsets):
    ref = rng.dirichlet(np.full(K, 1.5))
    rstar = off + rng.normal(0, 0.9, K)
    rhat = train(ref, rstar)
    Z = (ref * np.exp(rstar / beta)).sum()
    shift = np.mean(rhat - rstar)
    print(nm, "mean(rhat - r*) = %.3f, -beta log Z = %.3f, sum ref exp(rhat/beta) = %.4f"
          % (shift, -beta * np.log(Z), (ref * np.exp(rhat / beta)).sum()))
    res.append((ref, rstar, rhat, c, nm))

for ref, rstar, rhat, c, nm in res:
    s = 260 * ref
    axes[0].scatter(rstar, rhat, s=s, color=c, alpha=0.75, lw=0)
    xx = np.array([rstar.min() - 0.2, rstar.max() + 0.2])
    b0 = -beta * np.log((ref * np.exp(rstar / beta)).sum())   # theory: r* - beta log Z
    axes[0].plot(xx, xx + b0, color=c, lw=0.9, alpha=0.7)
    if nm == "prompt 2":
        axes[0].text(xx[1] + 0.12, xx[1] + b0, nm, color=c, fontsize=7.5, va="center", ha="left")
    elif nm == "prompt 1":
        axes[0].text(xx[0] + 0.2, xx[0] + b0 - 0.12, nm, color=c, fontsize=7.5, va="top", ha="left")
    else:
        axes[0].text(xx[0] - 0.1, xx[0] + b0, nm, color=c, fontsize=7.5, va="center", ha="right")
    axes[1].scatter(rstar - rstar.mean(), rhat - rhat.mean(), s=s, color=c, alpha=0.75, lw=0)
axes[0].set_xlabel(r"true reward $r^\star(x, y)$")
axes[0].set_ylabel(r"implicit reward $\hat r_\theta(x, y)$")
axes[0].set_title("(a) one line per prompt", loc="left", fontsize=8.5)
xx = np.array([-2.4, 2.4])
axes[1].plot(xx, xx, color="#777777", lw=0.8, ls="--", zorder=0)
axes[1].text(1.5, 0.85, "slope 1", fontsize=7.5, color="#555555", rotation=0)
axes[1].set_xlabel("true reward, minus its prompt mean")
axes[1].set_ylabel("implicit reward, minus its prompt mean")
axes[1].set_title("(b) the same, centred per prompt", loc="left", fontsize=8.5)
axes[1].set_xlim(-2.6, 2.6); axes[1].set_ylim(-2.6, 2.6)
allx = np.concatenate([rs - rs.mean() for _, rs, _, _, _ in res])
ally = np.concatenate([rh - rh.mean() for _, _, rh, _, _ in res])
allr = np.concatenate([rf for rf, _, _, _, _ in res])
dev = np.abs(ally - allx) * (allr < 0.02)
k = dev.argmax()
lm.annotate(axes[1], "rarely seen\n(few comparisons):\nnoisier", xy=(allx[k], ally[k]),
            xytext=(allx[k] - 1.0, ally[k] + 2.0), color="#555555")
lm.save(fig, __file__, "ch05_implicit")
