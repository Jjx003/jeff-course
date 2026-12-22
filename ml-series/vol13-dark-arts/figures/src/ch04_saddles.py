"""Ch 4: saddle-to-saddle dynamics in a deep linear network.

Two-layer linear network W2 W1 (5x5 each, 50 parameters) fit to a target
matrix M with singular values 4, 2, 1, 0.5, 0 by full-batch gradient descent
on L = ||W2 W1 - M||_F^2 / 2 from a tiny random init (scale 1e-4, seeded).
Every 5 steps: loss, singular values of W2 W1, and the full 50x50 Hessian's
smallest eigenvalue and number of negative eigenvalues (exact, via JAX).
Figure: ch04_saddles.pdf.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

D = 5
SV = np.array([4.0, 2.0, 1.0, 0.5, 0.0])


def experiment(T=560, eta=0.05):
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((D, D)))
    V, _ = np.linalg.qr(rng.standard_normal((D, D)))
    M = U @ np.diag(SV) @ V.T

    def loss(th):
        W1 = th[:D * D].reshape(D, D); W2 = th[D * D:].reshape(D, D)
        return 0.5 * jnp.sum((W2 @ W1 - M) ** 2)
    g = jax.jit(jax.grad(loss)); Hf = jax.jit(jax.hessian(loss))
    th = 1e-4 * rng.standard_normal(2 * D * D)
    rows = []
    for t in range(T + 1):
        if t % 5 == 0:
            W1 = th[:D * D].reshape(D, D); W2 = th[D * D:].reshape(D, D)
            ev = np.linalg.eigvalsh(np.array(Hf(th)))
            rows.append([t, float(loss(th)), *np.linalg.svd(W2 @ W1, compute_uv=False)[:4],
                         float(ev.min()), int((ev < -1e-6).sum())])
        th = th - eta * np.array(g(th))
    return np.array(rows)


if __name__ == "__main__":
    lm.setup(accent="9A6B12")
    R = experiment()
    t = R[:, 0]
    fig, (a0, a1) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw={"wspace": 0.55})
    a0.plot(t, R[:, 1], color=lm.ACCENT, lw=1.8)
    a0.set_yscale("log"); a0.set_ylim(5e-4, 30)
    a0.set_xlabel("step"); a0.set_ylabel("loss (log scale)")
    a0.set_title("(a) loss: plateau, drop, plateau, drop...", loc="left")
    ax2 = a0.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(t, R[:, 6], color=lm.CORAL, lw=1.1, ls="--")
    ax2.set_ylabel(r"Hessian $\lambda_{\min}$ (dashed)", color=lm.CORAL)
    ax2.tick_params(axis="y", colors=lm.CORAL)
    ax2.set_ylim(-4.6, 0.4)
    for lv, tt in [(-4, 20), (-2, 95), (-1, 200), (-0.5, 330)]:
        ax2.text(tt, lv - 0.12, f"{lv:g}", color=lm.CORAL, fontsize=7, va="top")
    cols = [lm.ACCENT, lm.BLUE, lm.GREEN, lm.PURPLE]
    for i in range(4):
        a1.plot(t, R[:, 2 + i], color=cols[i], lw=1.6)
        a1.axhline(SV[i], color=cols[i], lw=0.6, ls=":")
        a1.text(552, SV[i] + 0.08, f"target {SV[i]:g}", color=cols[i], fontsize=7.5, ha="right")
    a1.set_xlabel("step"); a1.set_ylabel("singular values of $\\mathbf{W}_2\\mathbf{W}_1$")
    a1.set_title("(b) one mode at a time", loc="left")
    lm.save(fig, __file__, "ch04_saddles")
    for r in R[::8]:
        print(np.round(r, 3))
