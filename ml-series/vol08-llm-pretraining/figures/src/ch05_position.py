"""Chapter 5: why next-token prediction rewards in-context learning.
Synthetic 'pretraining corpus': each document is written under one hidden
concept, here one of M = 200 random first-order Markov chains over V = 30
symbols (rows drawn from a Dirichlet(0.5) so each concept has a distinct
'style').  We compare exact per-position losses of three predictors:
  * oracle: knows the document's concept (the floor);
  * Bayes: the ideal next-token predictor, which must infer the concept
    from the context (posterior over concepts updated token by token);
  * no-context bigram: the concept-averaged transition table (what a model
    that cannot use anything but the previous token would learn).
Averaged over 8,000 sampled documents of 120 tokens (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(2)
M, V, T, NDOC = 200, 30, 120, 8000
P = rng.dirichlet(np.full(V, 0.5), size=(M, V))      # P[m, a, b] = p(b | a, concept m)
P = 0.995 * P + 0.005 / V                              # keep every probability positive
pi0 = np.full(V, 1.0 / V)
Pbar = P.mean(0)                                       # concept-averaged bigram table
loss_or = np.zeros(T); loss_bayes = np.zeros(T); loss_bi = np.zeros(T)
logP = np.log(P)
for d in range(NDOC):
    m = rng.integers(M)
    x = np.empty(T, int)
    x[0] = rng.choice(V, p=pi0)
    for t in range(1, T):
        x[t] = rng.choice(V, p=P[m, x[t - 1]])
    logw = np.full(M, -np.log(M))                       # log posterior over concepts
    loss_or[0] += np.log(V); loss_bayes[0] += np.log(V); loss_bi[0] += np.log(V)
    for t in range(1, T):
        a, b = x[t - 1], x[t]
        w = np.exp(logw - logw.max()); w /= w.sum()
        pb = w @ P[:, a, b]
        loss_bayes[t] += -np.log(pb)
        loss_or[t] += -logP[m, a, b]
        loss_bi[t] += -np.log(Pbar[a, b])
        logw = logw + logP[:, a, b]
loss_or /= NDOC; loss_bayes /= NDOC; loss_bi /= NDOC
pos = np.arange(T)
print("t=1", loss_bayes[1], "bi", loss_bi[1], "or", loss_or[1])
for t in [1, 2, 5, 10, 20, 50, 119]:
    print(t, round(loss_bayes[t], 3), round(loss_or[t], 3), round(loss_bi[t], 3))

fig, ax = lm.figure("text", aspect=0.55)
sl = slice(1, T)
ax.plot(pos[sl], loss_bi[sl], color=lm.GRAY, lw=1.3)
ax.plot(pos[sl], loss_bayes[sl], color=A, lw=1.9)
ax.plot(pos[sl], loss_or[sl], color=lm.CORAL, lw=1.3, ls=(0, (3, 2)))
ax.fill_between(pos[sl], loss_bayes[sl], loss_bi[sl], color=A, alpha=0.08, lw=0)
ax.text(118, loss_bi[100] - 0.03, "uses only the previous token", color=lm.GRAY,
        fontsize=7.2, ha="right", va="top")
ax.text(118, loss_or[100] - 0.05, "knows the hidden concept (the floor)", color=lm.CORAL,
        fontsize=7.2, ha="right", va="top")
lm.annotate(ax, "ideal predictor:\ninfers the concept\nfrom the context", xy=(9, loss_bayes[9]),
            xytext=(1.5, 2.82), color=A)
ax.text(35, 3.08, "the reward for in-context learning",
        color=A, fontsize=7.2, ha="center", va="center", style="italic")
ax.set_xscale("log")
ax.set_xlim(1, 120); ax.set_ylim(2.55, 3.45)
ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.set_xlabel("position in the document (tokens of context so far)", labelpad=1)
ax.set_ylabel("loss on the next token\n(nats)", labelpad=2)
lm.save(fig, __file__, "ch05_position")
