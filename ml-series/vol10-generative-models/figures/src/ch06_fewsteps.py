"""Chapter 6, figure ch06_fewsteps: stochastic (DDPM) vs deterministic (DDIM)
sampling with few steps.

Data: a mixture of 120 small Gaussians (std 0.05) along two interleaved
moons, so that the ideal noise predictor E[eps | x_t] is exact (no training).
Schedule: DDPM linear beta, T = 1000.  With N < 1000 steps the visited steps
are t_i = round(1000 (1 - i/N)^2), more closely spaced near the clean end.
Top row: ancestral DDPM steps with sigma^2 = 1 - abar_s/abar_t (the
"beta" choice of Chapter 5).  Bottom row: DDIM steps
x_s = sqrt(abar_s) x0_hat + sqrt(1 - abar_s) eps_hat.  Same starting noise.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture, clean_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")
T = 1000
AB = np.concatenate([[1.0], np.cumprod(1 - np.linspace(1e-4, 0.02, T))])


def moons(K):
    u = np.linspace(0, np.pi, K // 2)
    a = np.stack([np.cos(u), np.sin(u) - 0.25], 1)
    b = np.stack([1 - np.cos(u), 0.25 - np.sin(u)], 1)
    return (np.concatenate([a, b]) - np.array([0.5, 0.0])) * 1.1


M = Mixture(np.ones(120), moons(120), 0.05 ** 2)


def run(N, mode, x, seed=1):
    rng = np.random.default_rng(seed)
    u = np.linspace(1, 0, N + 1)
    ts = np.round(T * u ** 2).astype(int) if N < T else np.arange(T, -1, -1)
    for t, s in zip(ts[:-1], ts[1:]):
        at, as_ = AB[t], AB[s]
        eh = M.eps_hat(x, np.sqrt(at), np.sqrt(1 - at))
        x0 = (x - np.sqrt(1 - at) * eh) / np.sqrt(at)
        if mode == "ddim":
            x = np.sqrt(as_) * x0 + np.sqrt(1 - as_) * eh
        else:
            b = 1 - at / as_
            x = (x - b / np.sqrt(1 - at) * eh) / np.sqrt(1 - b)
            if s > 0:
                x = x + np.sqrt(b) * rng.standard_normal(x.shape)
    return x


x_start = np.random.default_rng(0).standard_normal((2000, 2))
Ns = [5, 10, 25, 1000]
fig, axs = plt.subplots(2, 4, figsize=(lm.WIDTHS["text"], 1.75),
                        gridspec_kw=dict(wspace=0.05, hspace=0.08))
for j, N in enumerate(Ns):
    for i, (mode, c) in enumerate([("ddpm", lm.CORAL), ("ddim", lm.BLUE)]):
        x = run(N, mode, x_start.copy())
        ax = axs[i, j]
        ax.scatter(M.m[:, 0], M.m[:, 1], s=6, color="#dddddd", lw=0, zorder=0)
        ax.scatter(x[:, 0], x[:, 1], s=0.7, lw=0, color=c, alpha=0.7)
        clean_axes(ax)
        ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.35, 1.35)
        if i == 0:
            ax.set_title(f"{N:,} steps", fontsize=8.5, pad=3)
axs[0, 0].set_ylabel("DDPM", fontsize=8.5, color=lm.CORAL)
axs[1, 0].set_ylabel("DDIM", fontsize=8.5, color=lm.BLUE)
lm.save(fig, __file__, "ch06_fewsteps")
