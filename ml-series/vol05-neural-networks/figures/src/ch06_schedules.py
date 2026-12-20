"""Chapter 6: learning-rate schedules and what they do to a network.
(a) Four schedules over K = 3000 steps with peak learning rate eta_peak:
    constant; step decay (/10 at 50% and 75%); 150-step linear warmup then
    cosine to zero; warmup-stable-decay (150-step warmup, constant, linear
    decay to zero over the last 20%).
(b) Adam (peak eta = 1e-2, minibatches of 64) training a 2-hidden-layer
    ReLU MLP (width 64) on the synthetic three-arm spirals with 20% of the
    labels replaced by random ones, so the loss cannot reach zero. Full-batch
    training loss, median over 3 seeds."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch06_common as C

lm.setup(accent="283593")
X0, y0 = C.spirals()
rng = np.random.default_rng(7)
flip = rng.random(len(y0)) < 0.2
y1 = y0.copy(); y1[flip] = rng.integers(0, 3, flip.sum())
C.spirals = lambda seed=0: (X0, y1)          # the noisy-label dataset
K, W, PEAK = 3000, 150, 1e-2


def constant(k, K): return 1.0
def stepdecay(k, K): return 1.0 if k < K // 2 else (0.1 if k < 3 * K // 4 else 0.01)
def cosine(k, K): return C.warmup_cosine(k, K, W)
def wsd(k, K):
    d = int(0.8 * K)
    return (k + 1) / W if k < W else (1.0 if k < d else (K - k) / (K - d))


SCHED = [("constant", constant, lm.GRAY), ("step decay", stepdecay, lm.GOLD),
         ("warmup + cosine", cosine, lm.ACCENT), ("warmup–stable–decay", wsd, lm.CORAL)]
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.27))
k = np.arange(K)
for name, f, col in SCHED:
    a1.plot(k, [f(i, K) for i in k], color=col, lw=1.5)
a1.set_xlim(0, K); a1.set_ylim(-0.03, 1.12)
a1.set_xlabel("step"); a1.set_ylabel("$\\eta_k / \\eta_{\\mathrm{peak}}$")
a1.set_title("(a) four schedules", loc="left")
bb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9)
a1.text(1600, 1.03, "constant", color="#5f646c", fontsize=7.5)
a1.text(1560, 0.14, "step decay", color="#a8781a", fontsize=7.5, bbox=bb)
a1.text(560, 0.55, "warmup + cosine", color=lm.ACCENT, fontsize=7.5, bbox=bb)
a1.text(1700, 0.80, "warmup–stable–\ndecay (WSD)", color=lm.CORAL, fontsize=7.5, bbox=bb)
lm.annotate(a1, "", xy=(2680, 0.55), xytext=(2350, 0.78), color=lm.CORAL)

finals = {}
for name, f, col in SCHED:
    runs = [C.train("adam", PEAK, sizes=(2, 64, 64, 3), steps=K, seed=s, sched=f, record_every=25)[:2]
            for s in range(3)]
    ks = runs[0][0]
    L = np.median(np.vstack([r[1] for r in runs]), 0)
    finals[name] = L[-1]
    a2.plot(ks, L, color=col, lw=1.3 if name != "constant" else 1.0)
print({n: round(v, 4) for n, v in finals.items()})
for name, yy, col in [("constant", 0.4405, "#5f646c"), ("step decay", 0.4305, "#a8781a"),
                      ("cosine", 0.4225, lm.ACCENT), ("WSD", 0.4145, lm.CORAL)]:
    a2.text(3060, yy, name, color=col, fontsize=7.5, va="center", clip_on=False)
a2.set_xlim(0, K); a2.set_ylim(0.41, 0.52)
a2.set_xlabel("step"); a2.set_ylabel("training loss (full batch)")
a2.set_title("(b) Adam on noisy-label spirals", loc="left")
lm.save(fig, __file__, "ch06_schedules")
