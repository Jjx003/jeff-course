"""Volume 13, Chapter 8 lab: small NumPy RL experiments (no JAX needed).

Two toy worlds, both small enough to run hundreds of seeds on a laptop CPU:

* A K-armed Bernoulli bandit with a softmax policy over K logits
  (gradient variance, reward offsets, entropy, stale samplers).
* "Apple and Treasure", a 5x5 gridworld. The agent starts in the top-left
  corner. Two steps down is an apple (+0.25, ends the episode); in the far
  corner, eight steps away, is a treasure (+1, ends the episode). Tabular
  softmax policy, REINFORCE with a per-time-step batch-mean baseline.

Every experiment is wrapped in cached(name, fn), which stores JSON in
figures/data/ch08_<name>.json so figure scripts never recompute.
Run this file directly to (re)compute every cache:  python3 ch08_lab.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


def cached(name: str, fn, refresh: bool = False):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"ch08_{name}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    out = fn()
    path.write_text(json.dumps(out, default=float))
    return out


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def entropy(p):
    return float(-(p * np.log(np.clip(p, 1e-300, None))).sum())


# ----------------------------------------------------------------------------
# The bandit
# ----------------------------------------------------------------------------
K = 10
MU = np.linspace(0.3, 0.7, K)          # arm k pays 1 with probability MU[k]; arm 10 is best


def bandit_grad_samples(p, n, c=0.0, baseline="none", rng=None):
    """One minibatch policy-gradient estimate for logits, batch size n."""
    a = rng.choice(K, size=n, p=p)
    R = (rng.random(n) < MU[a]).astype(float) + c
    if baseline == "loo":
        b = (R.sum() - R) / (n - 1)
    elif baseline == "exact":
        b = p @ MU + c
    else:
        b = 0.0
    sc = -np.tile(p, (n, 1))
    sc[np.arange(n), a] += 1.0
    return ((R - b)[:, None] * sc).mean(0)


def exp_cosine():
    """Cosine between a minibatch gradient and the true gradient, vs batch size."""
    rng = np.random.default_rng(0)
    th = np.array([0.4, -0.2, 0.1, 0.3, -0.4, 0.0, 0.2, -0.1, 0.1, -0.3])  # a slightly non-uniform policy
    p = softmax(th)
    g = p * (MU - p @ MU)                                  # exact gradient
    ns = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    variants = {"offset3": (3.0, "none"), "plain": (0.0, "none"), "loo": (0.0, "loo")}
    out = {"n": ns}
    for name, (c, base) in variants.items():
        cs = []
        for n in ns:
            vals = []
            for _ in range(600):
                gh = bandit_grad_samples(p, n, c, base, rng)
                vals.append(gh @ g / (np.linalg.norm(gh) * np.linalg.norm(g) + 1e-300))
            cs.append(float(np.mean(vals)))
        out[name] = cs
        # gradient noise scale B = tr(Sigma)/|g|^2 from single-sample gradients
        one = np.array([bandit_grad_samples(p, 2, c, base, rng) for _ in range(20000)])
        # n=2 estimates have covariance Sigma/2 (loo: slightly different, fine as a guide)
        tr = 2 * one.var(0).sum()
        out[name + "_Bnoise"] = float(tr / (g @ g))
    return out


def bandit_run(seed, c=0.0, baseline="none", n=8, lr=0.5, iters=500, every=5):
    rng = np.random.default_rng(seed)
    th = np.zeros(K)
    J, H, pb = [], [], []
    for t in range(iters):
        p = softmax(th)
        if t % every == 0:
            J.append(float(p @ MU)); H.append(entropy(p)); pb.append(float(p[-1]))
        th = th + lr * bandit_grad_samples(p, n, c, baseline, rng)
    p = softmax(th)
    return dict(J=J, H=H, pbest=pb, final_arm=int(np.argmax(p)), final_pmax=float(p.max()),
                final_J=float(p @ MU))


def exp_offset():
    variants = {"c=-1": (-1.0, "none"), "c=0": (0.0, "none"), "c=+1": (1.0, "none"),
                "c=+3": (3.0, "none"), "leave-one-out": (0.0, "loo")}
    out = {}
    for name, (c, base) in variants.items():
        out[name] = [bandit_run(s, c, base) for s in range(40)]
    return out


def bandit_offpolicy_run(seed, lag=0, c=0.0, n=256, lr=1.0, iters=400, every=4):
    """Uncorrected REINFORCE (no baseline) whose samples come from the policy `lag` updates ago."""
    rng = np.random.default_rng(seed)
    th = np.zeros(K)
    past = [th.copy()]
    J = []
    for t in range(iters):
        p = softmax(th)
        mu = softmax(past[max(0, len(past) - 1 - lag)])
        if t % every == 0:
            J.append(float(p @ MU))
        a = rng.choice(K, size=n, p=mu)
        R = (rng.random(n) < MU[a]).astype(float) + c
        sc = -np.tile(p, (n, 1))
        sc[np.arange(n), a] += 1.0
        th = th + lr * (R[:, None] * sc).mean(0)
        past.append(th.copy())
    return dict(J=J, final_J=float(softmax(th) @ MU), final_arm=int(np.argmax(softmax(th))))


def exp_shift():
    out = {}
    for lag in (0, 16):
        for c in (-4.0, -1.0, 0.0, 1.0):
            out[f"lag{lag}_c{c:+.0f}"] = [bandit_offpolicy_run(s, lag, c) for s in range(8)]
    return out


# ----------------------------------------------------------------------------
# Apple and Treasure gridworld
# ----------------------------------------------------------------------------
GH = GW = 5
NS = GH * GW
NA = 4                                    # up, down, left, right
START, APPLE, TREASURE = 0, 2 * GW + 0, 4 * GW + 4
_MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
NXT = np.zeros((NS, NA), int)
for _s in range(NS):
    _r, _c = divmod(_s, GW)
    for _a in range(NA):
        NXT[_s, _a] = min(max(_r + _MOVES[_a, 0], 0), GH - 1) * GW + min(max(_c + _MOVES[_a, 1], 0), GW - 1)


def _sample_actions(p_rows, rng):
    u = rng.random(len(p_rows))
    return np.minimum((u[:, None] > np.cumsum(p_rows, 1)).sum(1), NA - 1)


def grid_run(seed, iters=300, B=16, lr=1.0, Tmax=20, gamma=0.97, ent=0.0, rapple=0.25):
    """REINFORCE on Apple and Treasure. Returns per-iteration diagnostics."""
    rng = np.random.default_rng(seed)
    th = np.zeros((NS, NA))
    out = dict(ret=[], treasure=[], apple=[], ent0=[], entvis=[], surr=[])
    for it in range(iters):
        p = softmax(th)
        s = np.full(B, START)
        alive = np.ones(B, bool)
        Ss, As, Rs, Ms = [], [], [], []
        for t in range(Tmax):
            a = _sample_actions(p[s], rng)
            s2 = NXT[s, a]
            r = np.where(s2 == APPLE, rapple, 0.0) + np.where(s2 == TREASURE, 1.0, 0.0)
            Ss.append(s); As.append(a); Rs.append(r * alive); Ms.append(alive.copy())
            alive = alive & ~((s2 == APPLE) | (s2 == TREASURE))
            s = s2
        R, M, Sa, Aa = map(np.array, (Rs, Ms, Ss, As))
        G = np.zeros_like(R)
        g = np.zeros(B)
        for t in reversed(range(Tmax)):
            g = R[t] + gamma * g
            G[t] = g
        cnt = np.maximum(M.sum(1, keepdims=True), 1)
        b = (G * M).sum(1, keepdims=True) / cnt           # per-time-step batch-mean baseline
        Adv = (G - b) * M
        lp = np.log(p[Sa, Aa])
        out["surr"].append(float(-(lp * Adv).sum() / B))   # the surrogate loss we differentiate
        out["ret"].append(float(R.sum(0).mean()))
        out["treasure"].append(float((R == 1).any(0).mean()))
        out["apple"].append(float((R == rapple).any(0).mean()))
        out["ent0"].append(entropy(p[START]))
        Hrow = -(p * np.log(p)).sum(1)                     # entropy of every state's action distribution
        out["entvis"].append(float((Hrow[Sa] * M).sum() / M.sum()))   # averaged over visited states
        grad = np.zeros_like(th)
        sc = -p[Sa]
        sc[np.arange(Tmax)[:, None], np.arange(B)[None, :], Aa] += 1.0
        np.add.at(grad, Sa.ravel(), (Adv[..., None] * sc).reshape(-1, NA))
        if ent:
            ps = p[Sa]
            lps = np.log(ps)
            Hs = -(ps * lps).sum(-1, keepdims=True)
            np.add.at(grad, Sa.ravel(), (ent * M[..., None] * (-ps * (lps + Hs))).reshape(-1, NA))
        th += lr * grad / B
    return out


def _opt_action(s):
    r, c = divmod(s, GW)
    if (r, c) == (1, 0):
        return 3                       # step right, around the apple
    if r < GH - 1 and not (r + 1 == 2 and c == 0):
        return 1                       # down
    return 3                           # right


OPT = np.array([_opt_action(s) for s in range(NS)])


def grid_eval(p, rng, B=16, Tmax=20, rapple=0.25):
    s = np.full(B, START)
    alive = np.ones(B, bool)
    ret = np.zeros(B)
    for t in range(Tmax):
        a = _sample_actions(p[s], rng)
        s2 = NXT[s, a]
        ret += (np.where(s2 == APPLE, rapple, 0.0) + np.where(s2 == TREASURE, 1.0, 0.0)) * alive
        alive &= ~((s2 == APPLE) | (s2 == TREASURE))
        s = s2
    return float(ret.mean())


def grid_imitation_run(seed, iters=300, B=16, lr=1.0, eps=0.3, Tmax=20):
    """Supervised control: same policy, same lr, but labels come from a noisy expert's episodes."""
    rng = np.random.default_rng(seed)
    th = np.zeros((NS, NA))
    ret = []
    for it in range(iters):
        p = softmax(th)
        ret.append(grid_eval(p, rng))
        s = np.full(B, START)
        alive = np.ones(B, bool)
        grad = np.zeros_like(th)
        for t in range(Tmax):
            a_exp = OPT[s]
            sc = -p[s]
            sc[np.arange(B), a_exp] += 1.0
            np.add.at(grad, s[alive], sc[alive])
            a = np.where(rng.random(B) < eps, rng.integers(0, NA, B), a_exp)
            s2 = NXT[s, a]
            alive &= ~((s2 == APPLE) | (s2 == TREASURE))
            s = s2
        th += lr * grad / B
    return ret


def _thin(x, every=3):
    return [float(v) for v in np.asarray(x)[::every]]


def exp_hook():
    rl = [grid_run(s) for s in range(20)]
    im = [grid_imitation_run(s) for s in range(20)]
    return dict(rl=[r["ret"] for r in rl], imitation=im,
                rl_surr=[r["surr"] for r in rl], rl_ent=[r["entvis"] for r in rl],
                rl_treasure=[r["treasure"] for r in rl], rl_apple=[r["apple"] for r in rl])


def exp_seeds():
    """50 seeds each of two configurations for the statistics section."""
    out = {}
    for name, ent in (("A", 0.0), ("B", 0.01)):
        runs = [grid_run(1000 + s, ent=ent) for s in range(50)]
        out[name] = [float(np.mean(r["ret"][-30:])) for r in runs]
    return out


def exp_entbonus():
    out = {}
    for ent in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3):
        runs = [grid_run(2000 + s, ent=ent) for s in range(20)]
        out[f"{ent}"] = dict(final=[float(np.mean(r["ret"][-30:])) for r in runs],
                             treasure=[float(np.mean(r["treasure"][-30:])) for r in runs],
                             ent=[_thin(r["entvis"]) for r in runs[:8]],
                             ret=[_thin(r["ret"]) for r in runs[:8]])
    return out



def exp_batch():
    """For the solutions: Apple and Treasure at three batch sizes, same lr and updates."""
    out = {}
    for B in (4, 16, 64):
        runs = [grid_run(3000 + s, B=B) for s in range(20)]
        out[str(B)] = [float(np.mean(r["ret"][-30:])) for r in runs]
    return out


if __name__ == "__main__":
    import sys
    import time
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["cosine", "offset", "shift", "hook", "seeds",
                                                                     "entbonus", "batch"]
    for nm in names:
        t = time.time()
        cached(nm, globals()["exp_" + nm], refresh="--refresh" in sys.argv)
        print(nm, f"{time.time() - t:.1f}s")
