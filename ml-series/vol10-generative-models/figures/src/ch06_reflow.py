"""Chapter 6, figure ch06_reflow: a real (tiny) flow-matching model trained in
NumPy, before and after one round of rectification ("reflow").

Data: the two-moons Gaussian mixture of ch06_fewsteps (120 bumps, std 0.05).
Model: MLP [x (2) ++ sinusoidal emb(t) (16)] -> 128 -> 128 -> 128 -> 2, SiLU,
Adam (lr 2e-3, cosine decay), batch 400, 5,000 steps (3,000 for model 2).
Flow matching: t ~ U(0, 1), x_t = (1 - t) x_0 + t eps, target eps - x_0.
Sampling: Euler from t = 1 (noise) to t = 0 (data).
Reflow: draw 40,000 noise points, push each to data with 100 Euler steps of
model 1 to get pairs (x_0 = Phi(eps), eps), then train model 2 (fresh
weights, same recipe) on straight lines between these coupled pairs.
Rows: model 1, model 2.  Columns: trajectories (100 steps), samples with
1 Euler step, samples with 100 Euler steps.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture, MLP, Adam, time_embed, clean_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")


def moons(K):
    u = np.linspace(0, np.pi, K // 2)
    a = np.stack([np.cos(u), np.sin(u) - 0.25], 1)
    b = np.stack([1 - np.cos(u), 0.25 - np.sin(u)], 1)
    return (np.concatenate([a, b]) - np.array([0.5, 0.0])) * 1.1


M = Mixture(np.ones(120), moons(120), 0.05 ** 2)


def vnet(net, x, t):
    return net.forward(np.concatenate([x, time_embed(t)], 1))


def train(pair_fn, rng, iters=6000, batch=400, lr=2e-3):
    net = MLP(2 + 16, 128, 2, rng)
    opt = Adam(net.params(), lr=lr)
    ema = None
    for it in range(iters):
        x0, e = pair_fn(batch)
        t = rng.random(batch)
        xt = (1 - t)[:, None] * x0 + t[:, None] * e
        diff = vnet(net, xt, t) - (e - x0)
        loss = (diff ** 2).sum(1).mean()
        opt.step(net.backward(2 * diff / batch), lr * 0.5 * (1 + np.cos(np.pi * it / iters)))
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss
    print("final smoothed loss", ema)
    return net


def integrate(net, e, n_steps, keep_path=False):
    x = e.copy()
    path = [x.copy()]
    for i in range(n_steps, 0, -1):
        t = np.full(len(x), i / n_steps)
        x = x - vnet(net, x, t) / n_steps
        if keep_path:
            path.append(x.copy())
    return (x, np.array(path)) if keep_path else x


rng = np.random.default_rng(0)
net1 = train(lambda n: (M.sample(n, rng), rng.standard_normal((n, 2))), rng, iters=5000)

E = rng.standard_normal((40000, 2))
X0 = integrate(net1, E, 100)


def coupled(n):
    k = rng.integers(0, len(E), n)
    return X0[k], E[k]


net2 = train(coupled, rng, iters=3000)

e_plot = np.random.default_rng(5).standard_normal((2000, 2))
e_path = np.random.default_rng(6).standard_normal((26, 2)).clip(-2.1, 2.1)


def straightness(net):
    x1, P = integrate(net, e_path, 100, keep_path=True)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0)
    chord = np.linalg.norm(P[-1] - P[0], axis=1)
    return np.median(seg / chord)


fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["text"], 3.0),
                        gridspec_kw=dict(wspace=0.05, hspace=0.1))
for row, (net, name) in enumerate([(net1, "flow matching"), (net2, "after reflow")]):
    _, P = integrate(net, e_path, 100, keep_path=True)
    ax = axs[row, 0]
    ax.scatter(M.m[:, 0], M.m[:, 1], s=5, color="#dddddd", lw=0, zorder=0)
    for k in range(P.shape[1]):
        ax.plot(P[:, k, 0], P[:, k, 1], color="#777777", lw=0.7, alpha=0.9)
    ax.plot(P[0, :, 0], P[0, :, 1], "o", ms=1.6, color=lm.INK)
    ax.plot(P[-1, :, 0], P[-1, :, 1], "o", ms=1.6, color=lm.CORAL if row == 0 else lm.BLUE)
    r = straightness(net)
    print(name, "path length / chord:", r)
    for j, ns in enumerate([1, 100]):
        x = integrate(net, e_plot, ns)
        ax = axs[row, j + 1]
        ax.scatter(M.m[:, 0], M.m[:, 1], s=5, color="#dddddd", lw=0, zorder=0)
        ax.scatter(x[:, 0], x[:, 1], s=0.7, lw=0, alpha=0.7,
                   color=lm.CORAL if row == 0 else lm.BLUE)
    for ax in axs[row]:
        clean_axes(ax)
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.2, 2.2)
    axs[row, 0].set_ylabel(name, fontsize=8.5, color=lm.CORAL if row == 0 else lm.BLUE)
axs[0, 0].set_title("trajectories", fontsize=8.5, pad=3)
axs[0, 1].set_title("1 Euler step", fontsize=8.5, pad=3)
axs[0, 2].set_title("100 Euler steps", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch06_reflow")
