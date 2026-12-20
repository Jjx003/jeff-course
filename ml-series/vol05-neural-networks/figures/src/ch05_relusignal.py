"""Chapter 5: signal propagation in a deep ReLU network.
50 ReLU layers of width 256, no biases, 512 inputs x ~ N(0, I).
(a) forward: RMS of the activations h^(l) at each layer;
(b) backward: RMS of the error signal delta^(l), starting from a random
    N(0,1) error at the top and running BP2 down through the same network.
Weights W ~ N(0, s^2) with s^2 = 1/n (LeCun; equals Glorot when fan-in =
fan-out), 2/n (He), and 3/n. Dashed: the theory, (n s^2 / 2)^(l/2)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
n, depth, B = 256, 50, 512
schemes = [(r"$s^2=3/n$", 3.0, lm.CORAL), (r"He: $s^2=2/n$", 2.0, lm.ACCENT),
           (r"Glorot/LeCun: $s^2=1/n$", 1.0, lm.BLUE)]
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
ells = np.arange(1, depth + 1)
for name, c, col in schemes:
    rng = np.random.default_rng(1)
    Ws = [rng.standard_normal((n, n)) * np.sqrt(c / n) for _ in range(depth)]
    h = rng.standard_normal((B, n)); masks = []; fwd = []
    for W in Ws:
        a = h @ W.T; masks.append(a > 0); h = np.maximum(a, 0)
        fwd.append(np.sqrt(np.mean(h ** 2)))
    # backward: delta at the top layer, then BP2: delta_l = (delta_{l+1} W_{l+1}) * relu'(a_l)
    d = rng.standard_normal((B, n)) * masks[-1]; bwd = [None] * depth
    bwd[-1] = np.sqrt(np.mean(d ** 2))
    for l in range(depth - 2, -1, -1):
        d = (d @ Ws[l + 1]) * masks[l]
        bwd[l] = np.sqrt(np.mean(d ** 2))
    th = (c / 2) ** (ells / 2)
    axes[0].semilogy(ells, fwd, color=col, lw=1.7)
    axes[0].semilogy(ells, fwd[0] / th[0] * th, color=col, lw=0.8, ls=(0, (3, 2)))
    axes[1].semilogy(ells, bwd, color=col, lw=1.7)
    thb = (c / 2) ** ((depth - ells) / 2)
    axes[1].semilogy(ells, bwd[-1] * thb, color=col, lw=0.8, ls=(0, (3, 2)))
    print(name, fwd[0], fwd[9], fwd[-1], bwd[0], bwd[-1])
ax = axes[0]
ax.set_ylim(1e-8, 1e8); ax.set_xlim(0, 51)
ax.set_yticks([1e-8, 1e-4, 1, 1e4, 1e8])
ax.set_xlabel(r"layer $\ell$", labelpad=1); ax.set_ylabel("RMS size", labelpad=2)
ax.set_title(r"(a) forward: activations $\mathbf{h}^{(\ell)}$", fontsize=8.5, loc="left")
ax.text(2, 3e6, r"$s^2=3/n$", color=lm.CORAL, fontsize=8)
ax.text(30, 4, r"He, $s^2=2/n$", color=lm.ACCENT, fontsize=8)
ax.text(2, 1e-6, r"$s^2=1/n$", color=lm.BLUE, fontsize=8)
ax = axes[1]
ax.set_xlim(0, 51); ax.set_xlabel(r"layer $\ell$", labelpad=1)
ax.set_title(r"(b) backward: errors $\boldsymbol{\delta}^{(\ell)}$", fontsize=8.5, loc="left")
lm.annotate(ax, "errors start\nhere and\ntravel left", xy=(49.5, 1.6), xytext=(27, 2e4), color=lm.GRAY)
for a in axes: a.axhline(1, color="#DDDDDD", lw=0.6, zorder=0)
lm.save(fig, __file__, "ch05_relusignal")
