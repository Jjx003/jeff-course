"""Chapter 8 (margin): naive vs log-sum-exp cross-entropy in float32.
Two classes with logits (s, 0); the correct class is the second, so the exact
loss is ln(1 + e^s). The naive formula exponentiates first and overflows."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
s = np.arange(0, 121, 1.0).astype(np.float32)
naive, stable = [], []
with np.errstate(all="ignore"):
    for v in s:
        z = np.array([v, 0.0], np.float32)
        e = np.exp(z)
        naive.append(-np.log(e[1] / e.sum()))
        m = z.max()
        stable.append(-(z[1] - m - np.log(np.exp(z - m).sum())))
naive, stable = np.array(naive), np.array(stable)
first_bad = s[~np.isfinite(naive)][0]
print("naive first non-finite at s =", first_bad, "value", naive[~np.isfinite(naive)][0],
      "; float32 exp overflows above", np.log(np.finfo(np.float32).max))
fig, ax = lm.figure(1.5, aspect=1.0)
ok = np.isfinite(naive)
ax.plot(s, stable, color=lm.ACCENT, lw=2.2)
ax.plot(s[ok], naive[ok], color=lm.CORAL, lw=1.0, ls="--")
ax.axvline(88.7, color=lm.CORAL, lw=0.6, ls=":")
ax.plot([first_bad], [118], "x", color=lm.CORAL, ms=5, mew=1.3)
ax.text(80, 110, "naive\nformula:\n$+\\infty$", color=lm.CORAL, fontsize=7.5, ha="right", va="center")
ax.text(84, 8, "log-sum-\nexp", color=lm.ACCENT, fontsize=7.5, ha="right")
ax.set_xlim(0, 120); ax.set_ylim(0, 130)
ax.set_xticks([0, 40, 80, 120]); ax.set_yticks([0, 40, 80, 120])
ax.tick_params(labelsize=7.5)
ax.set_xlabel("logit gap $s$", fontsize=8); ax.set_ylabel("loss", fontsize=8)
lm.save(fig, __file__, "ch08_overflow")
