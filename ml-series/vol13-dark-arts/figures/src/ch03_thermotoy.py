"""Ch 3: weight decay as a thermostat, on a scale-invariant toy (NumPy).

A weight vector w in R^200 is scored only by its direction: L(w) = 1 - cos(w, u).
Minibatch noise is modelled by adding Gaussian noise (std 2 per coordinate)
to the direction we'd like to move in, then projecting onto the tangent plane
and dividing by |w| (exactly what a scale-invariant loss's gradient does).
Adam (beta1 .9, beta2 .95, lr .01) with decoupled weight decay lambda.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
N, ETA, SIG, T = 200, 0.01, 2.0, 4000


def run(lam, w0_rms=0.07, seed=0, b1=0.9, b2=0.95):
    rng = np.random.default_rng(seed)
    u = np.zeros(N); u[0] = 1.0
    w = rng.normal(size=N); w *= w0_rms * np.sqrt(N) / np.linalg.norm(w)
    m = np.zeros(N); v = np.zeros(N)
    rms, ang, loss = [], [], []
    for k in range(1, T + 1):
        nw = np.linalg.norm(w); wh = w / nw
        z = -u + SIG * rng.normal(size=N)
        g = (z - wh * (wh @ z)) / nw            # tangent to the sphere, scaled by 1/|w|
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        U = (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
        wn = (1 - ETA * lam) * w - ETA * U
        ang.append(np.arccos(np.clip(wn @ w / (np.linalg.norm(wn) * nw), -1, 1)))
        w = wn
        rms.append(np.linalg.norm(w) / np.sqrt(N)); loss.append(1 - w[0] / np.linalg.norm(w))
    return np.array(rms), np.array(ang), np.array(loss)


def smooth(x, k=50):
    return np.convolve(x, np.ones(k) / k, mode="valid")


if __name__ == "__main__":
    lams = [(0.0, lm.GRAY, r"$\lambda=0$"), (0.3, lm.BLUE, r"$\lambda=0.3$"),
            (3.0, lm.CORAL, r"$\lambda=3$")]
    res = {lam: run(lam) for lam, _, _ in lams}
    extra = [run(3.0, w0_rms=r0, seed=sd) for r0, sd in ((0.005, 1), (0.5, 2))]
    k = np.arange(1, T + 1)
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    fmt = FuncFormatter(lambda y, _: f"{y:g}")
    fig, axs = lm.figure("wide", aspect=0.36, ncols=3)
    ax = axs[0]
    for r in extra:
        ax.plot(k, r[0], color=lm.CORAL, lw=0.9, alpha=0.45)
    for (lam, c, lab) in lams:
        ax.plot(k, res[lam][0], color=c, lw=1.5)
        if lam:
            ax.axhline(np.sqrt(ETA / (2 * lam)), color=c, ls=(0, (3, 2)), lw=0.9)
    ax.plot(k, ETA * np.sqrt(k), color=lm.GRAY, ls=(0, (3, 2)), lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1]))
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("step $k$"); ax.set_ylabel("weight RMS")
    ax.set_title("(a) the norm", loc="left")
    ax.text(T * 0.9, 1.05, r"$\lambda=0$", color=lm.GRAY, fontsize=8, ha="right")
    ax.text(T * 0.9, 0.085, r"$\lambda=0.3$", color=lm.BLUE, fontsize=8, ha="right")
    ax.text(T * 0.9, 0.022, r"$\lambda=3$", color=lm.CORAL, fontsize=8, ha="right")
    ax.text(2.0, 0.0056, r"$\eta\sqrt{k}$", color=lm.GRAY, fontsize=8, ha="left")
    ax.set_xlim(1, T); ax.set_ylim(4e-3, 1.6)
    ax = axs[1]
    ks = k[49:]
    for (lam, c, lab) in lams:
        ax.plot(ks, smooth(res[lam][1]), color=c, lw=1.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1]))
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("step $k$"); ax.set_ylabel("angle turned per step (rad)")
    ax.set_title("(b) the effective step", loc="left")
    ax.text(300, 0.0062, r"$\lambda=0$", color=lm.GRAY, fontsize=8, ha="center")
    ax.text(T * 0.9, 0.0115, r"$\lambda=0.3$", color=lm.BLUE, fontsize=8, ha="right")
    ax.text(T * 0.9, 0.039, r"$\lambda=3$", color=lm.CORAL, fontsize=8, ha="right")
    ax.set_xlim(50, T); ax.set_ylim(2e-3, 0.12)
    ax = axs[2]
    for (lam, c, lab) in lams:
        ax.plot(ks, smooth(res[lam][2]), color=c, lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("step $k$"); ax.set_ylabel(r"loss $1-\cos(\mathbf{w},\mathbf{u})$")
    ax.set_title("(c) the loss", loc="left")
    ax.set_xlim(50, T); ax.set_ylim(0, 1.0)
    ax.text(T * 0.9, 0.015, r"$\lambda=0$", color=lm.GRAY, fontsize=8, ha="right")
    ax.text(T * 0.9, 0.20, r"$\lambda=0.3$", color=lm.BLUE, fontsize=8, ha="right")
    ax.text(T * 0.9, 0.52, r"$\lambda=3$", color=lm.CORAL, fontsize=8, ha="right")
    fig.tight_layout(w_pad=1.2)
    for lam, _, _ in lams:
        r = res[lam]
        print(f"lam={lam}: rms end {r[0][-1]:.4f} pred {np.sqrt(ETA/(2*lam)) if lam else ETA*np.sqrt(T):.4f}"
              f" angle(last500) {r[1][-500:].mean():.4f} pred {np.sqrt(2*ETA*lam)*np.sqrt(0.1/1.9):.4f} loss {r[2][-500:].mean():.3f}")
    for r in extra:
        print("extra init -> rms end", r[0][-1])
    lm.save(fig, __file__, "ch03_thermotoy")
