"""Ch07: grokking on addition mod 97 with a small MLP (standalone JAX).

Experiment: embed a and b (97 x 128 table), concatenate, one ReLU layer of 256,
97 logits; full-batch AdamW (lr 1e-3, betas 0.9/0.98, weight decay 1.0 or 0),
40% of the 97 x 97 table for training. Results are cached in
figures/data/ch07_grok.json (the runs take a few minutes each on an idle CPU).
Produces ch07_grok_curves.pdf and ch07_grok_fourier.pdf.
"""
import sys, pathlib, json
import numpy as np
from matplotlib.ticker import NullFormatter
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

P = 97
CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "ch07_grok.json"


def run(frac=0.4, wd=1.0, lr=1e-3, steps=8000, seed=0, d=128, H=256, every=50, conc=False):
    import jax, jax.numpy as jnp
    rng = np.random.default_rng(seed)
    a, b = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    a, b = a.ravel(), b.ravel()
    y = (a + b) % P
    perm = rng.permutation(P * P)
    ntr = int(frac * P * P)
    tr, te = perm[:ntr], perm[ntr:]
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    params = {"E": jax.random.normal(k[0], (P, d)),
              "W1": jax.random.normal(k[1], (2 * d, H)) / np.sqrt(2 * d),
              "b1": jnp.zeros(H),
              "W2": jax.random.normal(k[2], (H, P)) / np.sqrt(H)}

    def f(p, a, b):
        h = jnp.concatenate([p["E"][a], p["E"][b]], -1)
        return jax.nn.relu(h @ p["W1"] + p["b1"]) @ p["W2"]

    def loss(p, a, b, y):
        return -jnp.take_along_axis(jax.nn.log_softmax(f(p, a, b)), y[:, None], 1).mean()

    def acc(p, a, b, y):
        return (f(p, a, b).argmax(-1) == y).mean()

    A, B, Y = map(jnp.asarray, (a, b, y))
    tra, trb, trY, tea, teb, teY = A[tr], B[tr], Y[tr], A[te], B[te], Y[te]
    b1, b2, eps = 0.9, 0.98, 1e-8
    tmap = jax.tree_util.tree_map

    @jax.jit
    def step(p, m, v, t):
        g = jax.grad(loss)(p, tra, trb, trY)
        m = tmap(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = tmap(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        p = tmap(lambda w, m, v: w - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
                 - lr * wd * w, p, m, v)
        return p, m, v

    @jax.jit
    def metrics(p):
        return (loss(p, tra, trb, trY), acc(p, tra, trb, trY), loss(p, tea, teb, teY),
                acc(p, tea, teb, teY), jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(p))))

    m = tmap(jnp.zeros_like, params)
    v = tmap(jnp.zeros_like, params)
    keys = ("tr_loss", "tr_acc", "te_loss", "te_acc", "wnorm")
    log = {k: [] for k in ("step",) + keys}
    if conc:  # Fourier concentration of the embedding (top-6 share), from step 0
        log = {"step": [0], "conc6": [top6(params["E"])], "te_acc": [float(acc(params, tea, teb, teY))]}
    for t in range(1, steps + 1):
        params, m, v = step(params, m, v, float(t))
        if conc and t % every == 0:
            log["step"].append(t)
            log["conc6"].append(top6(params["E"]))
            log["te_acc"].append(float(acc(params, tea, teb, teY)))
        elif not conc and (t % every == 0 or t == 1):
            log["step"].append(t)
            for kk, x in zip(keys, metrics(params)):
                log[kk].append(float(x))
    log["E_final"] = np.asarray(params["E"]).tolist()
    return log


def spectrum(E):
    """Share of the embedding table's energy at each frequency k = 0..48 (k = 0 removed)."""
    F = np.fft.rfft(np.asarray(E), axis=0)
    pw = (np.abs(F) ** 2).sum(1)
    pw[0] = 0.0
    return pw / pw.sum()


def top6(E):
    return float(np.sort(spectrum(E))[::-1][:6].sum())


def compute():
    return {"main": [run(seed=s) for s in (0, 1, 2)],
            "wd0": [run(wd=0.0, seed=0)],
            "snap": run(seed=0, every=100, conc=True)}


if len(sys.argv) > 1 and sys.argv[1] == "--run":   # regenerate the cached runs (slow)
    CACHE.write_text(json.dumps(compute()))
if not CACHE.exists():
    sys.exit("no cached results: run  python3 ch07_grok.py --run  first")
D = json.loads(CACHE.read_text())
main, wd0 = D["main"], D["wd0"][0]


def first_cross(log, key, thr):
    for s, x in zip(log["step"], log[key]):
        if x >= thr:
            return s
    return None


for i, lg in enumerate(main):
    print("seed", i, "train>=0.99 at", first_cross(lg, "tr_acc", 0.99), "test>=0.9 at",
          first_cross(lg, "te_acc", 0.9), "final test", lg["te_acc"][-1], "wnorm", lg["wnorm"][0], lg["wnorm"][-1])
print("wd0: train>=0.99 at", first_cross(wd0, "tr_acc", 0.99), "final test", wd0["te_acc"][-1],
      "wnorm", wd0["wnorm"][0], wd0["wnorm"][-1])

# ---------------- curves ----------------
fig, axs = lm.figure("wide", aspect=0.33, ncols=3)
ax, bx, cx = axs
for i, lg in enumerate(main):
    st = np.array(lg["step"])
    ax.plot(st, lg["tr_acc"], color=lm.ACCENT, lw=1.0, ls="--", alpha=0.8)
    ax.plot(st, lg["te_acc"], color=lm.ACCENT, lw=1.6)
    bx.plot(st, lg["tr_loss"], color=lm.ACCENT, lw=1.0, ls="--", alpha=0.8)
    bx.plot(st, lg["te_loss"], color=lm.ACCENT, lw=1.6)
    cx.plot(st, lg["wnorm"], color=lm.ACCENT, lw=1.6)
st0 = np.array(wd0["step"])
ax.plot(st0, wd0["te_acc"], color=lm.GRAY, lw=1.4)
bx.plot(st0, wd0["te_loss"], color=lm.GRAY, lw=1.4)
cx.plot(st0, wd0["wnorm"], color=lm.GRAY, lw=1.4)
for z in axs:
    z.set_xscale("log")
    z.set_xlim(1, 8000)
    z.set_xlabel("training step")
ax.set_ylim(-0.03, 1.05)
ax.set_ylabel("accuracy")
ax.set_title("(a) accuracy", loc="left")
ax.text(12, 0.6, "train", color=lm.ACCENT, fontsize=7.5, ha="right")
ax.text(1500, 0.55, "test", color=lm.ACCENT, fontsize=7.5, ha="right")
ax.text(12, 0.04, "test,\nno weight decay", color=lm.GRAY, fontsize=7.5, ha="left", va="bottom")
bx.set_yscale("log")
bx.yaxis.set_minor_formatter(NullFormatter())
bx.set_ylabel("cross-entropy (nats)")
bx.set_title("(b) loss", loc="left")
cx.set_ylabel("weight norm")
cx.set_title("(c) total weight norm", loc="left")
fig.tight_layout(w_pad=1.2)
lm.save(fig, __file__, "ch07_grok_curves")

# ---------------- Fourier spectrum of the embedding table ----------------
sg, sm = spectrum(main[0]["E_final"]), spectrum(wd0["E_final"])
top = np.argsort(sg)[::-1][:8]
print("top frequencies (grokked):", [(int(k), round(float(sg[k]), 3)) for k in top])
print("share of top 6 (grokked):", np.sort(sg)[::-1][:6].sum(), "(memorising):", np.sort(sm)[::-1][:6].sum())
snap = D["snap"]
fig, (ax, bx) = lm.figure("text", aspect=0.36, ncols=2, sharey=True)
ks = np.arange(len(sg))
ymax = max(sg.max(), sm.max()) * 1.12
for z, sp, col, lab in ((ax, sg, lm.ACCENT, "(a) grokked (weight decay 1.0)"),
                        (bx, sm, lm.GRAY, "(b) memorised (no weight decay)")):
    z.bar(ks[1:], sp[1:], color=col, width=0.8)
    z.set_ylim(0, ymax)
    z.set_xlim(0, 49)
    z.set_title(lab, loc="left", fontsize=8)
    z.set_xlabel(r"frequency $k$")
ax.set_ylabel("share of energy")
for k in top[:6]:
    ax.text(k, sg[k] + ymax * 0.02, str(int(k)), ha="center", va="bottom", fontsize=7, color=lm.ACCENT)
fig.tight_layout(w_pad=1.0)
lm.save(fig, __file__, "ch07_grok_fourier")

st = np.array(snap["step"]); c6 = np.array(snap["conc6"]); ta = np.array(snap["te_acc"])
half = (c6[0] + c6[-1]) / 2
ih = int(np.argmax(c6 >= half))
print("conc0", c6[0], "conc_end", c6[-1], "half", half, "crossed at", st[ih], "test acc there", ta[ih])
for q in (500, 2000):
    i = int(np.where(st == q)[0][0]); print("step", q, "conc", c6[i], "test", ta[i])
print("test>10% first at", st[int(np.argmax(ta > 0.1))])
fig, cx = lm.figure("text", aspect=0.42)
cx.plot(st, c6, color=lm.ACCENT, lw=1.8)
cx.set_ylabel("top-6 energy share", color=lm.ACCENT)
cx.set_ylim(0, 0.65)
cx.set_xlabel("training step")
cx.set_xlim(0, st[-1])
cx.axhline(half, color=lm.ACCENT, lw=0.7, ls=":")
cx.text(150, half + 0.015, "half-way", color=lm.ACCENT, fontsize=7)
cx2 = cx.twinx()
cx2.plot(st, ta, color=lm.CORAL, lw=1.3, ls="--")
cx2.set_ylim(0, 1.05)
cx2.spines["right"].set_visible(True)
cx2.set_ylabel("test accuracy", color=lm.CORAL)
fig.tight_layout()
lm.save(fig, __file__, "ch07_grok_hidden")
