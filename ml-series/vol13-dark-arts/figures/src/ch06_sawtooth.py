"""Ch 6: Telgarsky's sawtooth, and how fragile it is.

Figure 1 (ch06_sawtooth): f^k for k = 1..4 and k = 10, where
f(z) = ReLU(2 ReLU(z) - 4 ReLU(z - 1/2)) is one layer of two ReLUs.
Figure 2 (ch06_sawnoise): perturb every parameter of the exact k = 10
network (2 ReLUs per layer, 70 numbers in all) by N(0, sigma^2) noise.
Measure (a) a zoomed look, (b) how many of the 1024 crossings of y = 1/2
survive, (c) mean |noisy - exact| on [0,1]. 20 noise draws per sigma, numpy,
seeded. Cached in figures/data/ch06_sawnoise.json.
"""
import sys, json, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "shared"))
import numpy as np
import lmstyle as lm

DATA = HERE.parents[1] / "data" / "ch06_sawnoise.json"
K = 10
SIGMAS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
relu = lambda z: np.maximum(z, 0)


def layers(k):
    # each layer: h = ReLU(w z + b) with w = (1, 1), b = (0, -1/2); then z' = c . h + c0
    return [dict(w=np.array([1.0, 1.0]), b=np.array([0.0, -0.5]), c=np.array([2.0, -4.0]), c0=np.array(0.0))
            for _ in range(k)]


def net(ps, x):
    z = x
    for p in ps:
        z = relu(np.outer(z, p["w"]) + p["b"]) @ p["c"] + p["c0"]
    return z


def crossings(y, level=0.5):
    s = np.sign(y - level); s = s[s != 0]
    return int((np.diff(s) != 0).sum())


def experiment():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 400001); y = net(layers(K), x)
    out = dict(sigmas=SIGMAS, cross=[], err=[], exact_cross=crossings(y))
    for s in SIGMAS:
        cs, es = [], []
        for _ in range(20):
            ps = [{kk: v + s * rng.standard_normal(np.shape(v)) for kk, v in p.items()} for p in layers(K)]
            yn = net(ps, x); cs.append(crossings(yn)); es.append(float(np.abs(yn - y).mean()))
        out["cross"].append(cs); out["err"].append(es)
    rng = np.random.default_rng(1)
    ps = [{kk: v + 1e-3 * rng.standard_normal(np.shape(v)) for kk, v in p.items()} for p in layers(K)]
    xz = np.linspace(0.40, 0.42, 3001)
    out["zoom_x"] = xz.tolist(); out["zoom_exact"] = net(layers(K), xz).tolist(); out["zoom_noisy"] = net(ps, xz).tolist()
    return out


def fig_sawtooth():
    fig, axes = lm.figure("wide", aspect=0.2, ncols=5, gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 2.2]))
    x = np.linspace(0, 1, 20001)
    for ax, k in zip(axes, [1, 2, 3, 4, 10]):
        ax.plot(x, net(layers(k), x), color=lm.ACCENT, lw=1.3 if k < 10 else 0.35)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1] if k == 1 else []); ax.set_ylim(-0.05, 1.08)
        teeth = 2 ** (k - 1)
        ax.set_title(f"$t^{{({k})}}$: {teeth} {'tooth' if teeth == 1 else 'teeth'}\n{2 * k} ReLUs", fontsize=7.5)
        if k == 10:
            ins = ax.inset_axes([0.62, 0.52, 0.36, 0.42])
            xz = np.linspace(0.5, 0.51, 2001)
            ins.plot(xz, net(layers(k), xz), color=lm.ACCENT, lw=0.9)
            ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)
            ins.set_facecolor("white")
            ax.text(0.80, 0.47, "zoom: 1% of the axis", transform=ax.transAxes, fontsize=6.5, ha="center", va="top",
                    color="#555555", bbox=dict(fc="white", ec="none", pad=0.5))
        if k > 1:
            ax.spines["left"].set_visible(False)
    lm.save(fig, __file__, "ch06_sawtooth")


def fig_noise(res):
    fig, (a1, a2, a3) = lm.figure("wide", aspect=0.3, ncols=3, gridspec_kw=dict(wspace=0.42))
    a1.plot(res["zoom_x"], res["zoom_exact"], color=lm.GRAY, lw=1.0)
    a1.plot(res["zoom_x"], res["zoom_noisy"], color=lm.CORAL, lw=1.0)
    a1.set_xticks([0.40, 0.41, 0.42]); a1.set_yticks([0, 0.5, 1])
    a1.set_title("(a) zoom, $\\sigma = 10^{-3}$", fontsize=8, loc="left")
    a1.text(0.4005, 1.06, "exact", color=lm.GRAY, fontsize=7); a1.text(0.4105, 1.06, "perturbed", color=lm.CORAL, fontsize=7)
    a1.set_ylim(-0.05, 1.18)
    s = np.array(res["sigmas"]); C = np.array(res["cross"]) / res["exact_cross"]; E = np.array(res["err"])
    for a, M, c in [(a2, C, lm.ACCENT), (a3, E, lm.CORAL)]:
        a.fill_between(s, M.min(1), M.max(1), color=c, alpha=0.18, lw=0)
        a.plot(s, M.mean(1), color=c, marker="o", ms=2.5)
        a.set_xscale("log"); a.set_xlabel("noise scale $\\sigma$")
    a2.set_ylim(0, 1.05); a2.set_ylabel("fraction of teeth that survive")
    a2.set_title("(b) the teeth are still there", fontsize=8, loc="left")
    a3.axhline(0.25, color=lm.GRAY, ls=":", lw=0.9); a3.axhline(1 / 3, color=lm.GRAY, ls="--", lw=0.9)
    a3.text(0.09, 0.235, "constant $\\hat y = 1/2$", fontsize=7, color=lm.GRAY, va="top", ha="right")
    a3.text(1.1e-6, 0.345, "unrelated\nsawtooth", fontsize=6.5, color=lm.GRAY)
    a3.set_ylim(0, 0.46); a3.set_ylabel("mean $|$error$|$ on $[0,1]$")
    a3.set_title("(c) …but in the wrong places", fontsize=8, loc="left")
    lm.save(fig, __file__, "ch06_sawnoise")


if __name__ == "__main__":
    lm.setup(accent="9A6B12")
    if not DATA.exists():
        DATA.write_text(json.dumps(experiment()))
    fig_sawtooth()
    fig_noise(json.loads(DATA.read_text()))
