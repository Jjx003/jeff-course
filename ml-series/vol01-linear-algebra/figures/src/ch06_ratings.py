"""Chapter 6: a synthetic ratings matrix is (nearly) low rank.

Produces
  ch06_ratings.pdf  (a) 40 users x 12 films star ratings, (b) singular values of
                    the centred matrix, (c) the films (and users) placed by the
                    top two singular directions: a "taste map".
Data are synthetic: each user and film gets a hidden 2-number taste vector
(sci-fi vs romance, light vs serious); rating = 3 + 1.2 * (user . film) + noise,
rounded and clipped to 1..5 stars. Film titles are invented.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")

FILMS = [  # (title, hidden taste: [sci-fi(+)/romance(-), light(+)/serious(-)], genre)
    ("Robo Pals",          [ 1.0,  0.9], 0),
    ("Moon Base Mayhem",   [ 0.8,  1.0], 0),
    ("Laser Llamas",       [ 1.1,  0.7], 0),
    ("Silent Orbit",       [ 1.0, -0.9], 1),
    ("Deep Colony",        [ 0.9, -1.0], 1),
    ("Dark Relay",         [ 1.1, -0.7], 1),
    ("Love, Actuarially",  [-1.0,  0.9], 2),
    ("Meet-Cute Street",   [-0.8,  1.0], 2),
    ("Second Date",        [-1.1,  0.8], 2),
    ("Winter Letters",     [-1.0, -0.9], 3),
    ("Tidewater",          [-0.9, -1.0], 3),
    ("Distant Shores",     [-1.1, -0.8], 3),
]
GCOL = [lm.BLUE, lm.PURPLE, lm.CORAL, lm.GOLD]
GNAME = ["sci-fi comedy", "sci-fi drama", "rom-com", "romantic drama"]

rng = np.random.default_rng(2006)
n_users = 40
users = rng.normal(0, 0.8, size=(n_users, 2))
F = np.array([f[1] for f in FILMS])
raw = 3 + 1.2 * users @ F.T + rng.normal(0, 0.35, size=(n_users, len(FILMS)))
R = np.clip(np.rint(raw), 1, 5)

mu = R.mean()
U, s, Vt = np.linalg.svd(R - mu, full_matrices=False)
# singular vectors have arbitrary signs: flip so the sci-fi comedies sit top right
for k in range(2):
    if Vt[k, :3].sum() < 0:
        U[:, k] *= -1; Vt[k] *= -1


def fig_ratings():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.85, 1.35], wspace=0.42,
                          left=0.06, right=0.99, bottom=0.23, top=0.9)
    a0, a1, a2 = (fig.add_subplot(gs[i]) for i in range(3))

    cm = lm.cmap()
    a0.imshow(R, cmap=cm, vmin=0.5, vmax=5, aspect="auto", interpolation="nearest")
    a0.set_xticks(range(12))
    a0.set_xticklabels([str(i + 1) for i in range(12)], fontsize=6)
    for t, f in zip(a0.get_xticklabels(), FILMS):
        t.set_color(GCOL[f[2]])
    a0.set_yticks([0, 9, 19, 29, 39]); a0.set_yticklabels(["1", "10", "20", "30", "40"], fontsize=6.5)
    a0.set_xlabel("film", fontsize=8); a0.set_ylabel("user", fontsize=8)
    a0.tick_params(length=0)
    for sp in a0.spines.values():
        sp.set_visible(False)
    a0.set_title("(a) star ratings", fontsize=8.5, loc="left")

    idx = np.arange(1, len(s) + 1)
    cols = [lm.ACCENT if i < 2 else lm.GRAY for i in range(len(s))]
    a1.bar(idx, s, color=cols, width=0.7)
    a1.set_xticks([1, 4, 8, 12]); a1.set_xlabel(r"$i$", fontsize=8)
    a1.set_ylabel(r"$\sigma_i$", fontsize=8)
    a1.text(3.0, s[0] * 0.85, "two big\nlayers", fontsize=7.5, color=lm.ACCENT)
    a1.text(5.5, s[2] + 3.0, "noise", fontsize=7.5, color=lm.GRAY)
    a1.set_title("(b) singular values", fontsize=8.5, loc="left")

    P = (Vt[:2].T * s[:2]) / np.sqrt(n_users)       # film coordinates
    Q = U[:, :2] * np.sqrt(n_users)                 # user coordinates (rescaled)
    Q = Q * (np.abs(P).max() / np.abs(Q).max()) * 0.9
    a2.axhline(0, color="#DDDDDD", lw=0.7, zorder=0); a2.axvline(0, color="#DDDDDD", lw=0.7, zorder=0)
    a2.scatter(Q[:, 0], Q[:, 1], s=7, color="#B8BEC6", zorder=1, lw=0)
    for (name, _, g), (x, y) in zip(FILMS, P):
        a2.scatter([x], [y], s=24, color=GCOL[g], zorder=3, edgecolor="white", lw=0.5)
    for g in range(4):
        c = P[[i for i, f in enumerate(FILMS) if f[2] == g]].mean(axis=0)
        r = np.abs(P).max() * 0.33
        a2.text(c[0] + np.sign(c[0]) * r * 0.25, c[1] + np.sign(c[1]) * r, GNAME[g], color=GCOL[g],
                fontsize=7.5, ha="center", va="bottom" if c[1] > 0 else "top")
    lim = np.abs(P).max() * 1.6
    a2.set_xlim(-lim, lim); a2.set_ylim(-lim, lim)
    a2.set_aspect("equal")
    a2.set_xticks([]); a2.set_yticks([])
    a2.set_xlabel(r"direction 1 ($\mathbf{v}_1$)", fontsize=8)
    a2.set_ylabel(r"direction 2 ($\mathbf{v}_2$)", fontsize=8)
    a2.set_title("(c) the taste map", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_ratings")
    print("singular values", np.round(s, 2))
    print("energy top2 of centred", (s[:2] ** 2).sum() / (s ** 2).sum())
    R2 = mu + (U[:, :2] * s[:2]) @ Vt[:2]
    print("rank-2 rms error vs stars", np.sqrt(np.mean((R2 - R) ** 2)),
          "vs hidden noiseless", np.sqrt(np.mean((R2 - (3 + 1.2 * users @ F.T)) ** 2)))
    print("mean", mu, "user0", R[0], np.round(R2[0], 2))


if __name__ == "__main__":
    fig_ratings()
