"""Chapter 2: train/test perplexity of n-gram models on Newton's Opticks.

Produces
  ch02_smoothing.pdf  (a) memorisation: MLE training perplexity and the share of
                      test words given probability zero; (b) test perplexity of
                      four smoothing methods vs n.
  ch02_lambda.pdf     margin figure: validation perplexity vs the interpolation
                      weight lambda (Jelinek-Mercer trigram).
Hyperparameters (k, lambda, D) are tuned on the validation split; the test split
is touched only for the final numbers.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch02_corpus import split, vocab, unkify, NGramLM, BOS, EOS

lm.setup(accent="7B241C")
tr, va, te = split()
V = vocab(tr)
tr, va, te = (unkify(x, V) for x in (tr, va, te))
ns = [1, 2, 3, 4, 5]


def zero_share(n):
    m = NGramLM(n, tr, V, "mle")
    z = tot = 0
    for s in te:
        t = [BOS] * (n - 1) + s + [EOS]
        for i in range(n - 1, len(t)):
            tot += 1
            z += m.prob(t[i], t[i - n + 1:i] if n > 1 else []) == 0
    return z / tot


train_ppl = [NGramLM(n, tr, V, "mle").perplexity(tr) for n in ns]
zeros = [zero_share(n) for n in ns]

grids = {"add": [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003],
         "jm": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
         "kn": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]}
res = {"add1": [], "add": [], "jm": [], "kn": []}
best = {"add": [], "jm": [], "kn": []}
for n in ns:
    res["add1"].append(NGramLM(n, tr, V, "add", 1.0).perplexity(te))
    for m, g in grids.items():
        p = min(g, key=lambda q: NGramLM(n, tr, V, m, q).perplexity(va))
        best[m].append(p)
        res[m].append(NGramLM(n, tr, V, m, p).perplexity(te))

print("n         ", ns)
print("train MLE ", [round(x, 1) for x in train_ppl])
print("zero share", [round(x, 3) for x in zeros])
for k, v in res.items():
    print(f"{k:10s}", [round(x, 1) for x in v], best.get(k, ""))

# ---------------- figure: two panels ----------------
fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2)
fig.subplots_adjust(wspace=0.62)
a1.plot(ns, train_ppl, "-o", color=lm.ACCENT, ms=4)
for n, p in zip(ns, train_ppl):
    a1.text(n + (0.12 if n < 5 else -0.1), p * (1.15 if n < 5 else 1.5), f"{p:.1f}", ha="left" if n < 5 else "center", fontsize=7.5, color=lm.ACCENT)
a1.set_yscale("log")
a1.set_yticks([1, 10, 100])
a1.set_yticklabels(["1", "10", "100"])
a1.set_ylim(0.8, 900)
a1.set_xticks(ns)
a1.set_xlabel("$n$ (context of $n-1$ words)")
a1.set_ylabel("training perplexity (MLE)", color=lm.ACCENT)
a1.set_title("(a) memorising the book", loc="left")
b = a1.twinx()
b.spines["right"].set_visible(True)
b.bar(ns, [100 * z for z in zeros], width=0.45, color=lm.CORAL, alpha=0.28, zorder=0)
b.set_ylim(0, 100)
b.set_ylabel("test words with $p=0$ (%)", color=lm.CORAL)
b.tick_params(axis="y", colors=lm.CORAL)
a1.set_zorder(b.get_zorder() + 1)
a1.patch.set_visible(False)
for n, z in zip(ns, zeros):
    b.text(n, 100 * z + 2.5, f"{100*z:.0f}%", ha="center", fontsize=7.5, color=lm.CORAL)

styles = [("add1", "add-one", lm.GRAY, "--"), ("add", "add-$k$ (tuned)", lm.GOLD, "-"),
          ("jm", "interpolation", lm.BLUE, "-"), ("kn", "Kneser–Ney", lm.ACCENT, "-")]
for key, lab, col, ls in styles:
    a2.plot(ns, res[key], ls, marker="o", color=col, ms=4, lw=1.8)
a2.set_yscale("log")
a2.set_xticks(ns)
a2.set_yticks([60, 100, 200, 500, 1000, 2000])
a2.set_yticklabels(["60", "100", "200", "500", "1000", "2000"])
a2.set_ylim(50, 3500)
a2.set_xlabel("$n$")
a2.set_ylabel("test perplexity")
a2.set_title("(b) smoothing methods on unseen text", loc="left")
a2.text(3.1, res["add1"][2] * 1.25, "add-one", color="#6B7078", ha="right", va="bottom", fontsize=8)
a2.text(3.25, res["add"][2] * 0.82, "add-$k$ (tuned $k$)", color=lm.WARN, ha="left", va="top", fontsize=8)
a2.text(5.2, res["jm"][-1], "interpolated", color=lm.BLUE, va="center", fontsize=8)
a2.text(5.2, res["kn"][-1] * 0.9, "Kneser–Ney", color=lm.ACCENT, va="center", fontsize=8)
a2.set_xlim(0.7, 6.4)
for n, p in zip(ns[1:], res["jm"][1:]):
    a2.text(n + (0.1 if n == 2 else 0), p * 1.1, f"{p:.0f}", ha="left" if n == 2 else "center", va="bottom", fontsize=7, color=lm.BLUE)
for n, p in zip(ns[1:], res["kn"][1:]):
    a2.text(n, p * 0.9, f"{p:.0f}", ha="center", va="top", fontsize=7, color=lm.ACCENT)
lm.save(fig, __file__, "ch02_smoothing")

# ---------------- margin figure: lambda sweep ----------------
lams = np.linspace(0.05, 0.95, 19)
vals = [NGramLM(3, tr, V, "jm", l).perplexity(va) for l in lams]
fig, ax = lm.figure("margin", aspect=0.85)
ax.plot(lams, vals, color=lm.BLUE, lw=1.5)
j = int(np.argmin(vals))
ax.plot(lams[j], vals[j], "o", color=lm.BLUE, ms=4)
ax.text(lams[j], vals[j] - 12, f"$\\lambda={lams[j]:.2f}$", ha="center", va="top", fontsize=7.5, color=lm.BLUE)
ax.set_xlabel("$\\lambda$", fontsize=8)
ax.set_ylabel("validation perplexity", fontsize=8)
ax.set_ylim(min(vals) - 35, min(max(vals), 260))
ax.tick_params(labelsize=7.5)
print("lambda sweep", [(round(l, 2), round(v, 1)) for l, v in zip(lams, vals)])
lm.save(fig, __file__, "ch02_lambda")
