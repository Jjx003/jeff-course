"""Ch02: the 10-armed testbed (one instance) and epsilon-greedy learning curves.

Produces
  ch02_testbed.pdf    -- reward distributions of one 10-armed testbed instance
  ch02_epsgreedy.pdf  -- average reward and % optimal action, 2000 runs x 1000 steps
Everything is simulated here with a seeded RNG (Sutton & Barto's testbed recipe:
true values q*(a) ~ N(0,1), rewards ~ N(q*(a), 1)).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT

# ---------------------------------------------------------------- testbed
rng = np.random.default_rng(7)
K = 10
mu = rng.normal(0, 1, K)
best = int(np.argmax(mu))

fig, ax = lm.figure("text", aspect=0.50)
samples = [rng.normal(m, 1, 4000) for m in mu]
parts = ax.violinplot(samples, positions=np.arange(1, K + 1), widths=0.78,
                      showextrema=False, points=200)
for i, b in enumerate(parts["bodies"]):
    col = A if i == best else lm.GRAY
    b.set_facecolor(col)
    b.set_edgecolor("none")
    b.set_alpha(0.55 if i == best else 0.28)
for i, m in enumerate(mu):
    col = A if i == best else lm.INK
    ax.plot([i + 1 - 0.36, i + 1 + 0.36], [m, m], color=col, lw=1.6)
ax.axhline(0, color=lm.GRAY, lw=0.6, ls=(0, (3, 3)), zorder=0)
ax.set_xticks(np.arange(1, K + 1))
ax.set_xlabel("arm $a$")
ax.set_ylabel("reward")
ax.set_ylim(-4.2, 5.4)
ax.set_xlim(0.4, K + 0.6)
lm.annotate(ax, r"true mean $\mu_a$", xy=(1 + 0.36, mu[0]),
            xytext=(1.25, 4.1))
lm.annotate(ax, f"best arm ($\\mu^* = {mu[best]:.2f}$)", xy=(best + 1, mu[best] + 1.9),
            xytext=(best + 1 - 3.4, 4.75), color=A)
lm.save(fig, __file__, "ch02_testbed")

# ---------------------------------------------------------------- epsilon-greedy
R, T = 2000, 1000
rng = np.random.default_rng(2024)
mus = rng.normal(0, 1, (R, K))
opt = mus.argmax(1)
eps_list = [0.0, 0.01, 0.1]
avg_rew = {}
pct_opt = {}
rows = np.arange(R)
for eps in eps_list:
    Q = np.zeros((R, K))
    N = np.zeros((R, K))
    rew = np.zeros(T)
    po = np.zeros(T)
    for t in range(T):
        # greedy with random tie-breaking
        noise = rng.random((R, K)) * 1e-9
        greedy = (Q + noise).argmax(1)
        explore = rng.random(R) < eps
        a = np.where(explore, rng.integers(0, K, R), greedy)
        r = rng.normal(mus[rows, a], 1)
        N[rows, a] += 1
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]
        rew[t] = r.mean()
        po[t] = (a == opt).mean()
    avg_rew[eps] = rew
    pct_opt[eps] = po
    print(f"eps={eps}: final avg reward {rew[-100:].mean():.3f}, %opt {po[-100:].mean():.3f}")
print("mean of max q*:", mus.max(1).mean())

cols = {0.0: lm.CORAL, 0.01: lm.GOLD, 0.1: A}
names = {0.0: r"$\varepsilon = 0$ (greedy)", 0.01: r"$\varepsilon = 0.01$", 0.1: r"$\varepsilon = 0.1$"}
fig, axs = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.45))
ts = np.arange(1, T + 1)
for eps in eps_list:
    axs[0].plot(ts, avg_rew[eps], color=cols[eps], lw=1.0)
    axs[1].plot(ts, 100 * pct_opt[eps], color=cols[eps], lw=1.1)
best_mean = mus.max(1).mean()
axs[0].axhline(best_mean, color=lm.GRAY, lw=0.8, ls=(0, (4, 3)))
axs[0].text(990, best_mean + 0.04, r"oracle: average $\mu^*$", ha="right",
            va="bottom", fontsize=8, color=lm.GRAY)
axs[0].set_ylabel("average reward")
axs[0].set_ylim(0, 1.75)
axs[1].set_ylabel("% optimal arm")
axs[1].set_ylim(0, 100)
for ax in axs:
    ax.set_xlabel("step $t$")
    ax.set_xlim(0, 1000)
lab_y_rew = {0.1: 1.47, 0.01: 1.25, 0.0: 1.0}
lab_y_opt = {0.1: 80, 0.01: 61, 0.0: 33.5}
for eps in eps_list:
    axs[0].text(1020, lab_y_rew[eps], names[eps].replace(" (greedy)", ""), color=cols[eps], fontsize=8,
                ha="left", va="center")
    axs[1].text(1020, lab_y_opt[eps], names[eps], color=cols[eps], fontsize=8,
                ha="left", va="center")
axs[0].text(-0.16, 1.02, "(a)", transform=axs[0].transAxes, fontsize=9, va="bottom")
axs[1].text(-0.16, 1.02, "(b)", transform=axs[1].transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_epsgreedy")
