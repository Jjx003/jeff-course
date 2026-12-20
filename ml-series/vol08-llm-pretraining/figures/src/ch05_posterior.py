"""Chapter 5: in-context learning as Bayesian inference over latent concepts.
Toy: three 'concepts' for prompts of the form  country -> ?
  language spoken, nationality adjective, capital city,
with prior weights 0.2 / 0.5 / 0.3 (hypothetical pretraining frequencies).
Under concept t, the model writes f_t(x) with prob 0.9 and any specific other
answer with prob 0.001.  Exact posteriors and predictive distributions for
the query 'Mexico ->' after 0, 1, 2 demonstrations.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
prior = np.array([0.2, 0.5, 0.3])
HIT, MISS = 0.9, 0.001
liks = [np.array([HIT, HIT, MISS]),   # France -> French
        np.array([HIT, MISS, MISS])]  # Brazil -> Portuguese
posts = [prior]
for l in liks:
    u = posts[-1] * l
    posts.append(u / u.sum())

def predictive(P):
    out = [sum(P[j] * (HIT if j == i else MISS) for j in range(3)) for i in range(3)]
    return np.array(out + [1 - sum(out)])

cols = [A, lm.CORAL, lm.GOLD]
concepts = ["language", "nationality", "capital"]
answers = ["Spanish", "Mexican", "Mexico\nCity", "other"]
acols = cols + [lm.GRAY]
prompts = ["Mexico $\\rightarrow$",
           "France $\\rightarrow$ French\nMexico $\\rightarrow$",
           "France $\\rightarrow$ French\nBrazil $\\rightarrow$ Portuguese\nMexico $\\rightarrow$"]
heads = ["(a) no examples", "(b) one example", "(c) two examples"]

def fmt(v):
    if v >= 0.99: return f"{v:.3f}"
    if v >= 0.005: return f"{v:.2f}"
    if v >= 0.0009: return f"{v:.3f}"
    return f"{v:.0e}".replace("e-0", "e-")

fig, axes = plt.subplots(3, 3, figsize=(lm.WIDTHS["wide"], 3.9),
                         gridspec_kw=dict(height_ratios=[0.62, 0.8, 1.0], hspace=0.42, wspace=0.12))
for c in range(3):
    axp = axes[0, c]
    axp.axis("off")
    axp.text(0.0, 1.05, heads[c], transform=axp.transAxes, fontsize=8.5, va="top", fontweight="bold", color=lm.INK)
    axp.text(0.03, 0.66, prompts[c], transform=axp.transAxes, fontsize=7.4, va="top",
             family="monospace", color=lm.INK, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F4F1F6", ec="#D9CFE0", lw=0.6))
    for r, (vals, labs, cc) in enumerate([(posts[c], concepts, cols),
                                          (predictive(posts[c]), [a.replace(chr(10), " ") for a in answers], acols)]):
        ax = axes[r + 1, c]
        n = len(vals)
        ax.barh(range(n)[::-1], vals, color=cc, height=0.66)
        for i, v in enumerate(vals):
            ax.text(v + 0.03, n - 1 - i, fmt(v), va="center", fontsize=7,
                    color=cc[i] if cc[i] != lm.GOLD else "#9C7414")
        ax.set_xlim(0, 1.25); ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n)[::-1])
        ax.set_yticklabels(labs if c == 0 else [], fontsize=7.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_color("#BBBBBB")
        if c == 0:
            ax.set_ylabel(["belief about the task", "next answer"][r], fontsize=8, labelpad=4)
lm.save(fig, __file__, "ch05_posterior")
for P in posts:
    print(np.round(P, 5), np.round(predictive(P), 4))
