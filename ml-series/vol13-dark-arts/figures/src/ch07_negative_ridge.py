"""Ch07: a spiked model. Many weak 'junk' features act as an implicit ridge, so
interpolation is (nearly) benign and the best explicit ridge is negative."""
import sys, pathlib, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

N, PS, S2, R2, TAIL = 100, 20, 0.25, 1.0, 50.0
rng = np.random.default_rng(5)


def draw(pt):
    v = TAIL / pt
    w = rng.standard_normal(PS) * np.sqrt(R2 / PS)
    Xs = rng.standard_normal((N, PS))
    Xt = rng.standard_normal((N, pt)) * np.sqrt(v)
    y = Xs @ w + np.sqrt(S2) * rng.standard_normal(N)
    return w, Xs, Xt, y, v


def test_err(w, Xs, Xt, y, v, lam):
    """Kernel-form ridge on all features; exact expected test MSE on fresh x."""
    G = Xs @ Xs.T + Xt @ Xt.T
    a = np.linalg.lstsq(G + lam * np.eye(N), y, rcond=None)[0]
    ws, wt = Xs.T @ a, Xt.T @ a
    return np.sum((ws - w) ** 2) + v * np.sum(wt ** 2) + S2


def compute():
    # (a) eigenvalues of the two Gram matrices, one draw
    w, Xs, Xt, y, v = draw(20000)
    ev_s = np.linalg.eigvalsh(Xs @ Xs.T)
    ev_t = np.linalg.eigvalsh(Xt @ Xt.T)

    # (b) test error against the explicit ridge lambda (p_t = 20000)
    lams = np.concatenate([np.arange(-42, 0, 2), np.arange(0, 41, 4), [60, 80, 100]])
    TR = 40
    E = np.zeros((TR, len(lams)))
    oracle = []
    for t in range(TR):
        w, Xs, Xt, y, v = draw(20000)
        for i, lam in enumerate(lams):
            E[t, i] = test_err(w, Xs, Xt, y, v, lam)
        ws = np.linalg.solve(Xs.T @ Xs + S2 * PS / R2 * np.eye(PS), Xs.T @ y)
        oracle.append(np.sum((ws - w) ** 2) + S2)
    Eb = E.mean(0)
    best = lams[np.argmin(Eb)]

    # (c) ridgeless test error against the number of junk features (total junk variance fixed)
    pts = np.array([10, 30, 50, 60, 70, 75, 78, 80, 82, 85, 90, 100, 130, 200, 400, 1000, 3000, 10000, 30000])
    Ec = []
    for pt in pts:
        es = []
        for t in range(30):
            w, Xs, Xt, y, v = draw(pt)
            X = np.hstack([Xs, Xt])
            wh = np.linalg.pinv(X) @ y
            es.append(np.sum((wh[:PS] - w) ** 2) + v * np.sum(wh[PS:] ** 2) + S2)
        Ec.append(np.median(es))
    Ec = np.array(Ec)

    return dict(ev_s=ev_s.tolist(), ev_t=ev_t.tolist(), **({"lams": lams.tolist(), "err": Eb.tolist(), "best_lambda": float(best),
                               "oracle": float(np.mean(oracle)), "pts": pts.tolist(), "ridgeless": Ec.tolist(),
                               "tail_eig_range": [float(ev_t.min()), float(ev_t.max())]}))


CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "ch07_negative_ridge.json"
if CACHE.exists():
    D = json.loads(CACHE.read_text())
else:
    D = compute()
    CACHE.write_text(json.dumps(D))
ev_s, ev_t = np.array(D["ev_s"]), np.array(D["ev_t"])
lams, Eb, best = np.array(D["lams"]), np.array(D["err"]), D["best_lambda"]
oracle = [D["oracle"]]
pts, Ec = np.array(D["pts"]), np.array(D["ridgeless"])
print("best lambda", best, "err", Eb.min(), "at 0:", Eb[lams == 0], "oracle", D["oracle"])
print(dict(zip(pts.tolist(), np.round(Ec, 3))))

fig, (ax, bx, cx) = lm.figure("wide", aspect=0.34, ncols=3, gridspec_kw=dict(width_ratios=[0.9, 1, 1]))
bins = np.linspace(0, 220, 45)
ax.hist(ev_s[ev_s > 1e-8], bins=bins, color=lm.BLUE, alpha=0.7, lw=0)
ax.hist(ev_t, bins=bins, color=lm.ACCENT, alpha=0.8, lw=0)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("eigenvalue")
ax.set_ylim(0, 75)
ax.text(68, 52, "junk: 20,000\nweak features\n(all near 50)", color=lm.ACCENT, fontsize=7.3)
ax.text(100, 12, "signal: 20 strong\nfeatures", color=lm.BLUE, fontsize=7.3)
ax.set_title("(a) eigenvalues of the two\nGram matrices", loc="left")

bx.plot(lams, Eb, color=lm.ACCENT, lw=1.8)
bx.axhline(np.mean(oracle), color=lm.GREEN, lw=0.9, ls="--")
bx.text(98, np.mean(oracle) + 0.006, "oracle", color=lm.GREEN,
        fontsize=7.5, ha="right", va="bottom")
bx.plot([best], [Eb.min()], "o", color=lm.CORAL, ms=4.5, zorder=4)
bx.plot([0], [Eb[lams == 0][0]], "o", color=lm.INK, ms=4, zorder=4, mfc="white")
lm.annotate(bx, f"best: $\\lambda\\approx{best:.0f}$", (best, Eb.min()), (-40, 0.50), color=lm.CORAL)
lm.annotate(bx, "interpolation ($\\lambda=0$)", (0, Eb[lams == 0][0]), (10, 0.385), color=lm.INK)
bx.axvline(0, color=lm.GRAY, lw=0.6, ls=":")
bx.set_xlabel(r"explicit ridge $\lambda$")
bx.set_ylabel("test MSE")
bx.set_ylim(0.28, 0.66)
bx.set_title("(b) sweep the explicit\nridge", loc="left")

cx.plot(pts + PS, Ec, color=lm.ACCENT, lw=1.6, marker="o", ms=2.5)
cx.set_xscale("log")
cx.set_yscale("log")
cx.axvline(N, color=lm.GRAY, lw=0.6, ls=":")
cx.axhline(S2, color=lm.GRAY, lw=0.6, ls="--")
cx.set_xlabel(r"total features $D = 20 + D_t$")
cx.set_ylabel("test MSE (ridgeless)")
cx.set_ylim(0.2, 30)
cx.set_yticks([0.25, 1, 10])
cx.set_yticklabels(["0.25", "1", "10"])
cx.text(1500, 0.55, "more junk,\nbetter fit", color=lm.ACCENT, fontsize=7.5, ha="center")
cx.set_title("(c) add junk features,\nno ridge at all", loc="left")
fig.tight_layout(w_pad=1.0)
lm.save(fig, __file__, "ch07_negative_ridge")
