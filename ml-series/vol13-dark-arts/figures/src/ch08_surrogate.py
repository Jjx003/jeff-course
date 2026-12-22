"""Ch 8: the surrogate 'loss' of REINFORCE says nothing about progress.
Return and surrogate loss for four Apple-and-Treasure seeds (two best, two worst)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")
d = lab.cached("hook", lab.exp_hook)


def smooth(x, k=10):
    x = np.asarray(x, float)
    c = np.convolve(x, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), c])


fig, (a1, a2) = lm.plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.0), sharex=True,
                                gridspec_kw=dict(hspace=0.18))
fin = np.array([np.mean(r[-30:]) for r in d["rl"]])
ok = [i for i in np.argsort(-fin)][:2]          # the two best seeds (found the treasure)
bad = [i for i in np.argsort(fin)][:2]          # the two worst (stayed at the apple)
it = np.arange(300)
for i, col in zip(ok + bad, [lm.ACCENT, lm.GOLD, lm.CORAL, lm.PURPLE]):
    a1.plot(it, smooth(d["rl"][i]), color=col, lw=1.2)
    a2.plot(it, d["rl_surr"][i], color=col, lw=0.6, alpha=0.85)
print("seeds", ok, bad)
a1.set_ylabel("return"); a1.set_ylim(0, 1.05)
a2.set_ylabel("surrogate loss")
a2.axhline(0, color=lm.GRAY, lw=0.6, ls=":")
a2.set_xlabel("update")
a1.text(5, 0.95, "what we care about", fontsize=8, va="top", color=lm.INK)
a2.text(0.01, 0.06, "what we differentiate", fontsize=8, va="bottom", color=lm.INK, transform=a2.transAxes)
a1.text(298, 0.84, "found the treasure", fontsize=8, ha="right", va="top", color=lm.ACCENT)
a1.text(298, 0.33, "stayed at the apple", fontsize=8, ha="right", va="bottom", color=lm.CORAL)
lm.save(fig, __file__, "ch08_surrogate")
