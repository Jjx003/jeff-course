"""Ch08: a tiny world model that dreams in pixels.

The pendulum of ch08_common is rendered as 24 x 24 greyscale frames. The
world model has two parts:
  * an encoder/decoder: principal component analysis (Vol. 1) keeping
    d = 12 components (a linear autoencoder), z = V (x - mean);
  * a latent dynamics model: an MLP (2d + 1 -> 128 -> 128 -> d) that predicts
    z_{t+1} - z_t from (z_t, z_{t-1}, u_t). Two frames are needed because one
    frame shows where the pendulum is but not how fast it moves.
Training data: 400 random-torque trajectories of 40 steps (16,000 frames).
The "dream" starts from two real frames and then runs on the model alone,
fed the same torques as the real pendulum. Seeds fixed.

ch08_dream : real frames (top) vs dreamed-and-decoded frames (bottom), and the
             angle read off each dreamed frame against the true angle
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
R, D, NT, T = 24, 12, 400, 40
yy, xx = np.mgrid[0:R, 0:R]
cx = cy = (R - 1) / 2


def render(th):
    th = np.atleast_1d(th)
    out = np.zeros((len(th), R, R))
    px, py = xx - cx, yy - cy
    for i, t in enumerate(th):
        bx, by = cx + 9 * np.sin(t), cy + 9 * np.cos(t)
        dx, dy = bx - cx, by - cy
        u = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(px - u * dx, py - u * dy)
        rod = np.exp(-d ** 2 / (2 * 0.6 ** 2))
        bob = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * 1.6 ** 2))
        out[i] = np.maximum(0.6 * rod, bob)
    return out.reshape(len(th), -1)


rng = np.random.default_rng(0)
X0 = np.stack([rng.uniform(-np.pi, np.pi, NT), rng.uniform(-5, 5, NT)], 1)
traj, U, x = [X0], [], X0
for t in range(T):
    u = rng.uniform(-C.UMAX, C.UMAX, NT)
    x = C.pend_step(x, u)
    traj.append(x); U.append(u)
traj, U = np.array(traj), np.array(U)
imgs = render(traj[..., 0].ravel()).reshape(T + 1, NT, -1)
flat = imgs.reshape(-1, R * R)
mean = flat.mean(0)
_, S, Vt = np.linalg.svd(flat - mean, full_matrices=False)
V = Vt[:D]
print(f"{len(flat)} frames; {D} components keep {100*(S[:D]**2).sum()/(S**2).sum():.1f}% of the variance")
Z = (imgs - mean) @ V.T
sc = Z.reshape(-1, D).std(0)
Zn = Z / sc
Xin = np.concatenate([Zn[1:-1], Zn[:-2], U[1:, :, None] / C.UMAX], -1).reshape(-1, 2 * D + 1)
Y = (Zn[2:] - Zn[1:-1]).reshape(-1, D)
net = C.MLP([2 * D + 1, 128, 128, D], np.random.default_rng(1))
mse = net.fit(Xin, Y, rng, epochs=30, batch=128, lr=1e-3)
print(f"latent dynamics: training MSE {mse:.5f} (variance of targets {Y.var():.3f})")

# ---- one dream
HD = 30
x = np.array([[0.3, 4.0]])
Ut = np.random.default_rng(7).uniform(-C.UMAX, C.UMAX, HD)
xs = [x]
for t in range(HD):
    x = C.pend_step(x, Ut[t]); xs.append(x)
th_true = np.array(xs)[:, 0, 0]
I_true = render(th_true)
Zt = (I_true - mean) @ V.T / sc
zp, z = Zt[0], Zt[1]
dream = [zp, z]
for t in range(1, HD):
    z, zp = z + net(np.concatenate([z, zp, [Ut[t] / C.UMAX]])[None])[0], z
    dream.append(z)
dream = np.array(dream)
I_dream = mean + (dream * sc) @ V
I_recon = mean + (Zt * sc) @ V                        # best the decoder can do
thg = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
Zg = (render(thg) - mean) @ V.T / sc


def read_angle(zz):
    return thg[np.argmin(((Zg - zz) ** 2).sum(1))]


th_dream = np.array([read_angle(zz) for zz in dream])
err = np.abs(C.wrap(th_dream - th_true))
for t in (2, 4, 6, 8, 10, 12, 16, 20, 24, 30):
    print(f"t={t:2d} ({t*C.DT:.2f} s): true {C.wrap(th_true[t]):+.2f}, dream {th_dream[t]:+.2f}, "
          f"|err| {err[t]:.2f}")

# ---- figure
FR = list(range(0, 24, 2))
fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
gs = fig.add_gridspec(3, len(FR), height_ratios=[1, 1, 1.35], hspace=0.18, wspace=0.06,
                      left=0.1, right=0.995, top=0.94, bottom=0.12)
from matplotlib.colors import LinearSegmentedColormap
cm_real = LinearSegmentedColormap.from_list("real", ["#FFFFFF", lm.INK])
cm_dream = LinearSegmentedColormap.from_list("dream", ["#FFFFFF", ACC])
for j, t in enumerate(FR):
    for row, (im, cmap) in enumerate(((I_true[t], cm_real), (I_dream[t], cm_dream))):
        ax = fig.add_subplot(gs[row, j])
        ax.imshow(im.reshape(R, R), cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6)
            sp.set_color(lm.CORAL if (row == 1 and t < 2) else "#C9CED4")
        if row == 0:
            ax.set_title(f"{t*C.DT:.1f} s", fontsize=7.2, pad=2)
        if j == 0:
            ax.set_ylabel("real" if row == 0 else "dream", fontsize=8, rotation=0,
                          ha="right", va="center", labelpad=4)
axl = fig.add_subplot(gs[2, :])
tt = np.arange(HD + 1) * C.DT
axl.plot(tt, C.wrap(th_true), color=lm.INK, lw=1.6)
axl.plot(tt, th_dream, color=ACC, lw=1.4, ls=(0, (4, 1.5)))
axl.set_xlim(0, HD * C.DT)
axl.set_ylim(-np.pi, np.pi)
axl.set_yticks([-np.pi, 0, np.pi]); axl.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
axl.set_ylabel(r"angle $\theta$", fontsize=8)
axl.set_xlabel("time (s)", fontsize=8, labelpad=1)
axl.text(0.43, 1.6, "real", color=lm.INK, fontsize=7.6)
axl.text(0.15, -2.4, "angle read off the dreamed frames", color=ACC, fontsize=7.6)
lm.save(fig, __file__, "ch08_dream")
