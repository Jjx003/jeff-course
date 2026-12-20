"""Chapter 8, Section 2: why the soft loss is multiplied by T^2.

For the logits of Example 8.1 (teacher v = (8, 5, 3, -2), student
z = (6, 2, 3, 0)), the size of the soft-loss gradient with respect to the
student's logits, ||(p - q)/T||, against the temperature T, with and
without the T^2 factor.  The dashed line is the high-temperature limit
||(z - mean z) - (v - mean v)|| / K of the T^2-scaled gradient (logit
matching).  Exact softmaxes; nothing is approximated except the limit.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="424949")
v = np.array([8.0, 5.0, 3.0, -2.0])
z = np.array([6.0, 2.0, 3.0, 0.0])
K = len(v)


def sm(a, T):
    e = np.exp((a - a.max()) / T)
    return e / e.sum()


Ts = np.geomspace(1, 100, 200)
g = np.array([np.linalg.norm((sm(z, T) - sm(v, T)) / T) for T in Ts])
limit = np.linalg.norm((z - z.mean()) - (v - v.mean())) / K
for T in (1, 3, 10, 100):
    gi = np.linalg.norm((sm(z, T) - sm(v, T)) / T)
    print(f"T={T}: |grad| {gi:.5f}, T^2|grad| {T * T * gi:.4f}")
print("limit", limit)

fig, ax = lm.figure("text", aspect=0.48)
ax.plot(Ts, g, color=lm.GRAY, lw=1.8)
ax.plot(Ts, Ts ** 2 * g, color=lm.ACCENT, lw=1.8)
ax.axhline(limit, color=lm.ACCENT, lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 100); ax.set_ylim(1e-4, 3)
ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"])
ax.set_xlabel("temperature $T$")
ax.set_ylabel("size of the soft-loss\ngradient on the logits")
ax.text(3.6, 0.13, r"with the $T^2$ factor: levels off", color=lm.ACCENT, fontsize=8)
ax.text(1.08, limit * 1.35, "logit-matching limit (dashed)", color=lm.ACCENT, fontsize=7.5)
ax.text(1.25, 0.0025, "without it: falls like $1/T^2$", color="#666666", fontsize=8)
lm.save(fig, __file__, "ch08_tscale")
