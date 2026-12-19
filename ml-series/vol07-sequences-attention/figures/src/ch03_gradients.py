"""Chapter 3: memory and gradients in small recurrent networks.

  ch03_memory.pdf   (a) a one-unit RNN's response to a single input pulse for
                    several recurrent weights w; (b) fixed points of h -> tanh(w h)
  ch03_vanish.pdf   norm of the Jacobian dh_T/dh_k against the distance T-k in
                    random 64-unit tanh RNNs, for several recurrent gains
  ch03_cliff.pdf    (a) loss surface of a one-unit RNN with a cliff, and gradient
                    descent with and without gradient-norm clipping; (b) zoom on
                    the clipped steps

Everything is computed exactly from the equations in the chapter (seeded RNG).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

# ====================================================================== memory
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.3))
ws = [(0.5, lm.GRAY), (0.9, lm.BLUE), (1.0, lm.PURPLE), (2.0, lm.ACCENT)]
Tm = 25
t = np.arange(0, Tm + 1)
for w, c in ws:
    h, hs = 0.0, [0.0]
    for k in range(1, Tm + 1):
        x = 1.0 if k == 1 else 0.0
        h = np.tanh(w * h + x)
        hs.append(h)
    a1.plot(t, hs, color=c, lw=1.8, marker="o", ms=2.2)
    print(f"w={w}: h_1..h_6 =", np.round(hs[1:7], 3), " h_25 =", round(hs[-1], 4))
a1.text(Tm + 0.4, 0.957, "$w=2$", color=lm.ACCENT, va="center", fontsize=8)
a1.text(Tm + 0.4, 0.27, "$w=1$", color=lm.PURPLE, va="center", fontsize=8)
a1.text(Tm + 0.4, 0.07, "$w=0.9$", color=lm.BLUE, va="center", fontsize=8)
a1.text(4.2, 0.12, "$w=0.5$", color=lm.GRAY, va="center", fontsize=8)
a1.annotate("input pulse $x_1=1$", xy=(1.2, 0.77), xytext=(4.5, 0.8), fontsize=8,
            color=lm.INK, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=lm.INK))
a1.set_xlim(0, Tm + 3.5)
a1.set_ylim(-0.03, 1.05)
a1.set_xlabel("time step $t$")
a1.set_ylabel("hidden state $h_t$")
a1.set_title("(a) how long a pulse is remembered", loc="left", fontsize=8.5)

hh = np.linspace(-1.25, 1.25, 400)
a2.plot(hh, hh, color="#BBBBBB", lw=0.9, ls="--")
a2.text(1.02, 1.17, "$h$", color="#999999", fontsize=8)
for w, c in [(0.5, lm.GRAY), (2.0, lm.ACCENT)]:
    a2.plot(hh, np.tanh(w * hh), color=c, lw=1.8)
# fixed points
hstar = 1.0
for _ in range(100):
    hstar = np.tanh(2 * hstar)
a2.plot([0], [0], "o", ms=5, mfc="white", mec=lm.ACCENT, mew=1.4, zorder=5)
a2.plot([hstar, -hstar], [hstar, -hstar], "o", ms=5, color=lm.ACCENT, zorder=5)
a2.plot([0], [0], "o", ms=2.5, color=lm.GRAY, zorder=6)
a2.text(0.45, 0.06, r"$\tanh(0.5h)$", color=lm.GRAY, fontsize=8)
a2.text(-0.6, -1.13, r"$\tanh(2h)$", color=lm.ACCENT, fontsize=8)
lm.annotate(a2, f"stable: $h^*={hstar:.3f}$", xy=(hstar - 0.03, hstar + 0.02), xytext=(-1.17, 0.9),
            color=lm.ACCENT)
lm.annotate(a2, "unstable for $w=2$", xy=(0.02, -0.02), xytext=(0.25, -0.52), color=lm.ACCENT)
a2.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
a2.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
a2.set_xlim(-1.25, 1.25)
a2.set_ylim(-1.25, 1.25)
a2.set_xlabel("$h_{t-1}$")
a2.set_ylabel("$h_t$")
a2.set_title("(b) fixed points of $h\\mapsto\\tanh(wh)$", loc="left", fontsize=8.5)
print("fixed point for w=2:", hstar, " slope there:", 2 * (1 - hstar ** 2))
lm.save(fig, __file__, "ch03_memory")

# ====================================================================== vanish
rng = np.random.default_rng(1)
Hn, Tn, trials = 64, 60, 20
gains = [(0.8, lm.GRAY), (1.0, lm.BLUE), (1.2, lm.PURPLE), (1.6, lm.GOLD), (2.0, lm.ACCENT)]
fig, ax = lm.figure("text", aspect=0.62)
for g, c in gains:
    res = []
    for _ in range(trials):
        W = g * np.linalg.qr(rng.normal(size=(Hn, Hn)))[0]      # all singular values = g
        U = rng.normal(0, 0.5, (Hn, 4))
        h, hs = np.zeros(Hn), []
        for _ in range(Tn):
            h = np.tanh(W @ h + U @ rng.normal(size=4))
            hs.append(h)
        J, norms = np.eye(Hn), []
        for k in range(Tn - 1, -1, -1):
            norms.append(np.linalg.norm(J, 2))
            J = J @ (np.diag(1 - hs[k] ** 2) @ W)                  # one more step back
        res.append(norms)
    m = np.exp(np.mean(np.log(res), axis=0))                        # geometric mean
    d = np.arange(Tn)
    ax.semilogy(d, m, color=c, lw=1.9)
    last = int(np.nonzero(m > 3e-9)[0][-1])
    if last == Tn - 1:
        ax.text(Tn + 0.8, m[-1], f"$g={g}$", color=c, va="center", fontsize=8)
    else:                                   # label just right of where the curve leaves the frame
        ax.text(last + 1.8, 4e-9, f"$g={g}$", color=c, va="bottom", ha="left", fontsize=8)
    print(f"g={g}: norm at distance 1,5,10,20,40: ", np.round(m[[1, 5, 10, 20, 40]], 5))
d = np.arange(0, 61)
ax.semilogy(d, 0.8 ** d, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
ax.text(Tn + 0.8, 0.8 ** 60, "$0.8^{\\,T-k}$", color="#777777", va="center", fontsize=8)
ax.axhline(1, color="#DDDDDD", lw=0.7, zorder=0)
ax.set_xlim(0, Tn + 7)
ax.set_ylim(1e-9, 1e3)
ax.set_xlabel("distance back in time, $T-k$")
ax.set_ylabel(r"$\|\partial \mathbf{h}_T / \partial \mathbf{h}_k\|$")
lm.save(fig, __file__, "ch03_vanish")

# ====================================================================== cliff
Tc, h0, target = 25, 0.5, 0.7


def final_state(w, b):
    h = np.full(np.broadcast(w, b).shape, h0)
    for _ in range(Tc):
        h = np.tanh(w * h + b)
    return h


def loss_grad(w, b):
    hs = [h0]
    for _ in range(Tc):
        hs.append(np.tanh(w * hs[-1] + b))
    L = (hs[-1] - target) ** 2
    dh, gw, gb = 2 * (hs[-1] - target), 0.0, 0.0
    for k in range(Tc, 0, -1):                 # BPTT for a scalar RNN
        da = dh * (1 - hs[k] ** 2)
        gw += da * hs[k - 1]
        gb += da
        dh = da * w
    return L, np.array([gw, gb])


wg = np.linspace(0.4, 2.6, 500)
bg = np.linspace(-0.6, 0.6, 400)
WW, BB = np.meshgrid(wg, bg)
LL = (final_state(WW, BB) - target) ** 2


def descend(start, eta, clip, n):
    p, path = np.array(start, float), [np.array(start, float)]
    for _ in range(n):
        _, g = loss_grad(*p)
        nrm = np.linalg.norm(g)
        if clip is not None and nrm > clip:
            g = g * clip / nrm
        p = p - eta * g
        path.append(p.copy())
    return np.array(path)


start, eta = (1.2, -0.079), 0.1
plain = descend(start, eta, None, 1)
clipd = descend(start, eta, 0.3, 40)
L0, g0 = loss_grad(*start)
L1, g1 = loss_grad(*plain[1])
print(f"start loss {L0:.3f} grad {g0} |g|={np.linalg.norm(g0):.1f}")
print(f"unclipped lands at {plain[1]} loss {L1:.4f} |grad| there {np.linalg.norm(g1):.2e}")
for i in (1, 2, 3, 5, 10, 40):
    print(f"clipped step {i}: {clipd[i]} loss {loss_grad(*clipd[i])[0]:.5f}")

fig, (ax, az) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                             gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.42))
im = ax.imshow(LL, origin="lower", extent=[wg[0], wg[-1], bg[0], bg[-1]], aspect="auto",
               cmap=lm.cmap(), vmin=0, vmax=3)
cb = fig.colorbar(im, ax=az, fraction=0.06, pad=0.04)
cb.set_label("loss $(h_{25}-0.7)^2$", fontsize=8)
cb.outline.set_visible(False)
ax.contour(WW, BB, final_state(WW, BB), levels=[target], colors=[lm.GOLD], linewidths=0.9,
           linestyles="dashed")
# unclipped step: direction towards its landing point, drawn to the frame edge
dvec = plain[1] - plain[0]
tmax = (bg[-1] - start[1]) / dvec[1]
end = np.array(start) + 0.97 * tmax * dvec
ax.annotate("", xy=tuple(end), xytext=start, arrowprops=dict(arrowstyle="-|>", color=lm.BLUE,
            lw=1.6, mutation_scale=10), zorder=5)
ax.text(end[0] + 0.05, end[1] - 0.03, "unclipped step lands at\n"
        f"$(w,b)=({plain[1][0]:.2f},\\,{plain[1][1]:.2f})$,\nwhere the gradient is $\\approx 10^{{-7}}$",
        color=lm.BLUE, fontsize=7.5, va="top")
ax.plot(*start, "o", color="white", mec=lm.INK, ms=5, zorder=7)
# zoom window
zw, zb = (1.17, 1.29), (-0.10, 0.02)
ax.add_patch(plt.Rectangle((zw[0], zb[0]), zw[1] - zw[0], zb[1] - zb[0], fill=False,
                           ec=lm.INK, lw=0.8, zorder=8))
ax.text(zw[0] - 0.03, zb[0] - 0.02, "(b)", color=lm.INK, fontsize=7.5, ha="right", va="top")
b_lab = float(bg[np.argmin(np.abs(final_state(1.75, bg) - target))])
lm.annotate(ax, "loss $=0$ ($h_{25}=0.7$)", xy=(1.75, b_lab), xytext=(1.62, 0.17), color=lm.GOLD)
ax.text(1.42, -0.53, "plateau: $h_{25}$\nends near $-1$", color="white", fontsize=7.5)
ax.text(2.08, -0.36, "valley:\n$h_{25}$ near $+1$", color=lm.INK, fontsize=7.5)
ax.set_xlim(wg[0], wg[-1])
ax.set_ylim(bg[0], bg[-1])
ax.set_xlabel("recurrent weight $w$")
ax.set_ylabel("bias $b$")
ax.set_title("(a) the loss surface", loc="left", fontsize=8.5)

# (b) zoom on the start: the clipped steps
zg_w = np.linspace(*zw, 300)
zg_b = np.linspace(*zb, 300)
ZW, ZB = np.meshgrid(zg_w, zg_b)
az.imshow((final_state(ZW, ZB) - target) ** 2, origin="lower", extent=[*zw, *zb],
          aspect="auto", cmap=lm.cmap(), vmin=0, vmax=3)
az.contour(ZW, ZB, final_state(ZW, ZB), levels=[target], colors=[lm.GOLD], linewidths=1.0,
           linestyles="dashed")
az.annotate("", xy=tuple(np.array(start) + 0.012 * dvec), xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=1.6, mutation_scale=10), zorder=5)
az.text(zw[0] + 0.004, zb[1] - 0.006, "unclipped step:\nlength 6, off\nthe map",
        color=lm.BLUE, fontsize=7.5, va="top")
az.plot(clipd[:4, 0], clipd[:4, 1], "-o", color=lm.INK, ms=3, lw=1.2, zorder=6)
az.plot(*start, "o", color="white", mec=lm.INK, ms=5.5, zorder=7)
for i in (1, 2, 3):
    az.text(clipd[i, 0] + 0.005, clipd[i, 1] - 0.002, f"{i}", color=lm.INK, fontsize=7.5,
            va="center")
az.text(start[0] - 0.005, start[1], "start", color=lm.INK, fontsize=7.5, va="center", ha="right")
az.text(1.226, -0.062, "clipped steps\n(length 0.03 each)", color=lm.INK, fontsize=7.5,
        va="center")
az.set_xlim(*zw)
az.set_ylim(*zb)
az.set_xlabel("$w$")
az.set_ylabel("$b$")
az.set_title("(b) zoom: three clipped steps", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_cliff")
