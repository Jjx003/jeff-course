"""Ch 5: DPO never stops pushing; IPO aims for a finite target.

(a) Both losses as functions of the implicit-reward margin
    beta * h, where h = log[pi(y_w)/pi_ref(y_w)] - log[pi(y_l)/pi_ref(y_l)]:
    DPO: -log sigma(beta h);  IPO with tau = beta: (h - 1/(2 tau))^2 = (beta h - 1/2)^2 / beta^2,
    drawn here as (beta h - 1/2)^2 (the constant 1/beta^2 only rescales it).
(b, c) A tabular policy over four responses, pi_ref = (0.4, 0.3, 0.2, 0.1),
    trained on a dataset in which y_1 beat y_2 every single time
    (deterministic preference). beta = tau = 0.1. Plain gradient descent on
    the logits, same step size for both losses. (b) the margin h;
    (c) log pi_theta(y_2), the loser's log-probability. All numbers synthetic.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda t: 1 / (1 + np.exp(-t))
beta = 0.1
ref = np.array([0.4, 0.3, 0.2, 0.1]); lref = np.log(ref)


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def run(kind, T=100000, eta=2.0):
    z = lref.copy(); H, KLs = [], []; LP = []
    for t in range(T):
        p = softmax(z); lp = np.log(p)
        h = (lp[0] - lref[0]) - (lp[1] - lref[1])
        H.append(h); KLs.append((p * (lp - lref)).sum()); LP.append(lp[1])
        m = beta * h
        dLdm = -sig(-m) if kind == "dpo" else 2 * (m - 0.5)   # IPO loss times tau^2
        g = np.zeros(4); g[0] += 1; g[1] -= 1          # dh/dz (softmax terms cancel)
        z -= eta * dLdm * beta * g
    return np.array(H), np.array(LP), softmax(z)


Hd, Kd, pd = run("dpo")
Hi, Ki, pi_ = run("ipo")
print("DPO final h", Hd[-1].round(2), "logp_l", Kd[-1].round(2), "p", pd.round(4))
print("IPO final h", Hi[-1].round(3), "logp_l", Ki[-1].round(3), "p", pi_.round(4))

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.42)
a = fig.add_subplot(gs[0, 0])
m = np.linspace(-1.5, 3.5, 400)
a.plot(m, -np.log(sig(m)), color=lm.ACCENT)
a.plot(m, (m - 0.5) ** 2, color=lm.CORAL)
a.axvline(0.5, color=lm.CORAL, lw=0.6, ls=":")
a.set_ylim(0, 2.2); a.set_xlim(-1.5, 3.5)
a.text(2.6, 0.22, "DPO", color=lm.ACCENT, fontsize=8)
a.text(0.7, 1.6, "IPO", color=lm.CORAL, fontsize=8)
lm.annotate(a, "target\n" + r"$\beta h=\frac{1}{2}$", xy=(0.52, 0.03), xytext=(2.25, 0.8), color=lm.CORAL)
a.set_xlabel(r"implicit-reward margin $\beta h$")
a.set_ylabel("loss for one pair")
a.set_title("(a) the two losses", loc="left", fontsize=8.5)

steps = np.arange(1, len(Hd) + 1)
b = fig.add_subplot(gs[0, 1])
b.semilogx(steps, Hd, color=lm.ACCENT); b.semilogx(steps, Hi, color=lm.CORAL)
b.axhline(1 / (2 * beta), color=lm.CORAL, lw=0.6, ls=":")
b.text(steps[-1], Hd[-1] + 1.0, "DPO: still climbing", color=lm.ACCENT, fontsize=7.3, ha="right")
b.text(steps[-1], Hi[-1] + 3, "IPO: settles at 5", color=lm.CORAL, fontsize=7.3, ha="right", va="bottom")
b.set_xlabel("step"); b.set_ylabel(r"margin $h$ (nats)")
b.set_xlim(1, steps[-1]); b.set_ylim(0, max(Hd.max() * 1.15, 8))
b.set_title(r"(b) margin, $y_1$ always wins", loc="left", fontsize=8.5)

c = fig.add_subplot(gs[0, 2])
c.semilogx(steps, Kd, color=lm.ACCENT); c.semilogx(steps, Ki, color=lm.CORAL)
c.set_xlabel("step"); c.set_ylabel(r"$\log \pi_\theta(y_2)$, the loser")
c.set_xlim(1, steps[-1]); c.set_ylim(Kd.min() * 1.1, 0.3)
c.text(steps[-1] * 0.25, Kd[-1] + 4.0, "DPO", color=lm.ACCENT, fontsize=7.3, ha="right", va="bottom")
c.text(steps[-1], Ki[-1] - 2.5, "IPO", color=lm.CORAL, fontsize=7.3, ha="right", va="top")
c.set_title("(c) the loser's fate", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch05_ipo")
