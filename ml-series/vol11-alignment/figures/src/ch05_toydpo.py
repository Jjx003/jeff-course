"""Ch 5: DPO, run on a toy, lands on the RLHF optimum.

One prompt, K = 10 possible responses, a tabular policy (one logit per
response) initialised at pi_ref. Hidden 'true' rewards r* generate
preferences through Bradley--Terry. Pairs are drawn from pi_ref.
DPO (beta = 0.5) is trained by full-batch gradient descent
  - on the exact expected loss (as if there were infinitely many
    comparisons), and
  - on a finite sample of N = 400 comparisons (seeded).
Target: pi* = pi_ref exp(r*/beta) / Z, the optimum of the KL-regularised
objective with the true reward. All numbers are synthetic.
(a-d) the policy at four moments (exact-loss run), outline = pi*;
(e) KL(pi_theta || pi*) against step for both runs.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(3)
K, beta = 10, 0.5
ref = rng.dirichlet(np.full(K, 2.0))
rstar = np.sort(rng.normal(0, 0.8, K))          # responses sorted by true reward
pstar = ref * np.exp(rstar / beta); pstar /= pstar.sum()
sig = lambda t: 1 / (1 + np.exp(-t))
lref = np.log(ref)


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


Ptrue = sig(rstar[:, None] - rstar[None, :])     # P(i beats j)

# exact expected loss: pairs (i, j) ~ ref x ref, label ~ BT
W_exact = ref[:, None] * ref[None, :] * Ptrue     # weight of "i won against j"
# finite sample
N = 400
i = rng.choice(K, N, p=ref); j = rng.choice(K, N, p=ref)
win = rng.random(N) < Ptrue[i, j]
wi, li = np.where(win, i, j), np.where(win, j, i)
W_fin = np.zeros((K, K))
np.add.at(W_fin, (wi, li), 1.0 / N)


def grad(z, W):
    """Gradient of sum_{w,l} W[w,l] * -log sig(beta (h_w - h_l)) wrt logits z."""
    p = softmax(z); h = np.log(p) - lref
    m = beta * (h[:, None] - h[None, :])
    G = W * (1 - sig(m)) * beta                   # d(-loss)/d m, per pair
    gh = G.sum(1) - G.sum(0)                      # d(-loss)/d h
    return -(gh - p * gh.sum())                   # chain rule through log-softmax


def kl(p, q):
    return (p * np.log(p / q)).sum()


def run(W, steps, eta):
    z = lref.copy(); hist, snaps = [], {}
    for t in range(steps + 1):
        if t in (0, 25, 150, 3000):
            snaps[t] = softmax(z)
        hist.append(kl(softmax(z), pstar))
        z -= eta * grad(z, W) / W.sum()
    return np.array(hist), snaps, softmax(z)


h_ex, snaps, p_ex = run(W_exact, 3000, 4.0)
h_fin, _, p_fin = run(W_fin, 3000, 4.0)
print("KL(ref||*)", kl(ref, pstar).round(3), "final exact", h_ex[-1], "finite", h_fin[-1].round(4))
print("ref", ref.round(3)); print("p*", pstar.round(3)); print("exact", p_ex.round(3))
print("r*", rstar.round(2))
assert h_ex[-1] < 1e-6

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.55, 1.75], wspace=0.22)
x = np.arange(K)
for k, t in enumerate([0, 25, 150, 3000]):
    a = fig.add_subplot(gs[0, k])
    a.bar(x, snaps[t], width=0.72, color=lm.ACCENT, alpha=0.85)
    a.step(np.r_[x - 0.5, K - 0.5], np.r_[pstar, pstar[-1]], where="post",
           color=lm.CORAL, lw=1.0)
    a.set_ylim(0, 0.68); a.set_xlim(-0.7, K - 0.3)
    a.set_xticks([]); a.set_title(f"({'abcd'[k]}) step {t}", loc="left", fontsize=8.5)
    if k == 0:
        a.set_ylabel(r"$\pi_\theta(y)$")
        a.set_yticks([0, 0.3, 0.6])
        a.text(0.5, 0.63, r"outline: $\pi^\star$", ha="left", fontsize=7, color=lm.CORAL)
    else:
        a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlabel("response\n(by true reward)", fontsize=7)
a = fig.add_subplot(gs[0, 5])
steps = np.arange(len(h_ex))
a.semilogy(steps[1:], h_ex[1:], color=lm.ACCENT, lw=1.6)
a.semilogy(steps[1:], h_fin[1:], color=lm.PURPLE, lw=1.6)
a.set_xscale("log")
a.set_ylim(1e-5, 2); a.set_xlim(1, 3000)
a.text(250, 2.5e-5, "infinite data:\nexactly $\\pi^\\star$", color=lm.ACCENT, fontsize=7.3, ha="center")
a.text(300, h_fin[-1] * 4.5, f"400 comparisons", color=lm.PURPLE, fontsize=7.3, ha="center")
a.set_xlabel("gradient step")
a.set_ylabel(r"KL$(\pi_\theta \,\Vert\, \pi^\star)$")
a.set_title("(e) distance to the optimum", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_toydpo")
