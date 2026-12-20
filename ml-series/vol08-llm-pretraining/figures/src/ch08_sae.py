"""Chapter 8: a sparse autoencoder recovers features stored in superposition.
Synthetic data (disclosed in the caption): 48 ground-truth feature directions,
random unit vectors in d = 16 dimensions.  Each input activates each feature
independently with probability 0.04 (about 1.9 features per input), with a
magnitude drawn from Uniform(0.5, 1.5); the activation vector is the sum.
SAE: m = 64 latents, f = ReLU(W_e (x - b_d) + b_e), x_hat = W_d f + b_d,
decoder columns kept at unit length, loss = |x - x_hat|^2 + lambda |f|_1,
trained with Adam in NumPy."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(0)
n, d, m, PACT = 48, 16, 64, 0.04
F = rng.normal(size=(n, d)); F /= np.linalg.norm(F, axis=1, keepdims=True)


def data(B, r):
    a = (r.random((B, n)) < PACT) * r.uniform(0.5, 1.5, (B, n))
    return a @ F, a


def train(lam, steps=6000, B=512, lr=2e-3, seed=1):
    r = np.random.default_rng(seed)
    Wd = r.normal(size=(d, m)); Wd /= np.linalg.norm(Wd, axis=0)
    We = Wd.T.copy(); be = np.zeros(m); bd = np.zeros(d)
    P = [We, be, Wd, bd]; M = [np.zeros_like(q) for q in P]; S = [np.zeros_like(q) for q in P]
    for t in range(1, steps + 1):
        x, _ = data(B, r)
        pre = (x - bd) @ We.T + be; f = np.maximum(pre, 0)
        err = f @ Wd.T + bd - x
        dxh = 2 * err / B
        dpre = (dxh @ Wd + lam * (f > 0) / B) * (pre > 0)
        g = [dpre.T @ (x - bd), dpre.sum(0), dxh.T @ f, dxh.sum(0) - (dpre @ We).sum(0)]
        for q, gg, mm, vv in zip(P, g, M, S):
            mm *= 0.9; mm += 0.1 * gg; vv *= 0.999; vv += 0.001 * gg * gg
            q -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        Wd /= np.linalg.norm(Wd, axis=0, keepdims=True)
    x, _ = data(20000, np.random.default_rng(5))
    f = np.maximum((x - bd) @ We.T + be, 0)
    fvu = ((f @ Wd.T + bd - x) ** 2).sum(1).mean() / ((x - x.mean(0)) ** 2).sum(1).mean()
    return dict(We=We, be=be, Wd=Wd, bd=bd, fvu=fvu, l0=(f > 0).sum(1).mean())


main = train(0.8)
cos = F @ main["Wd"]                        # (n, m)
rec_sae = np.sort(cos.max(1))[::-1]
rec_neur = np.sort(np.abs(F).max(1))[::-1]
x, _ = data(20000, np.random.default_rng(6))
_, _, Vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
rec_pca = np.sort(np.abs(F @ Vt.T).max(1))[::-1]
print("SAE: fvu %.3f  L0 %.2f  features with cos>0.9: %d/%d" % (main["fvu"], main["l0"], (rec_sae > 0.9).sum(), n))
print("median max cos: sae %.3f neurons %.3f pca %.3f" % (np.median(rec_sae), np.median(rec_neur), np.median(rec_pca)))

sweep = [(lam, train(lam, steps=4000)) for lam in [0.1, 0.2, 0.4, 0.8, 1.6]]
for lam, r in sweep:
    print("lam", lam, "L0 %.2f fvu %.3f" % (r["l0"], r["fvu"]))

fig, axes = plt.subplots(2, 2, figsize=(lm.WIDTHS["text"], 3.7),
                         gridspec_kw=dict(hspace=0.62, wspace=0.42))
# (a) one neuron responds to many features
j = 3
ax = axes[0, 0]
resp = F[:, j]
ax.bar(range(n), resp, width=0.8, color=np.where(np.abs(resp) > 0.3, lm.CORAL, lm.GRAY))
ax.axhline(0, color="#777", lw=0.6)
ax.set_title(f"(a) neuron {j}: polysemantic", fontsize=8.5, loc="left")
ax.set_xlabel("which feature is on", fontsize=7.5); ax.set_ylabel("activation", fontsize=7.5)
ax.set_xticks([0, 16, 32, 47]); ax.tick_params(labelsize=7)
# (b) an SAE latent responds to one
fi = int(np.argsort(cos.max(1))[-5])           # a well-recovered feature
k = int(np.argmax(cos[fi]))
fresp = np.maximum(F @ main["We"][k] - main["bd"] @ main["We"][k] + main["be"][k], 0)
ax = axes[0, 1]
ax.bar(range(n), fresp, width=0.8, color=np.where(fresp > 0.05, A, lm.GRAY))
ax.axhline(0, color="#777", lw=0.6)
ax.set_title(f"(b) SAE latent {k}: monosemantic", fontsize=8.5, loc="left")
ax.set_xlabel("which feature is on", fontsize=7.5)
ax.set_xticks([0, 16, 32, 47]); ax.tick_params(labelsize=7)
ax.annotate(f"feature {fi}", xy=(fi, fresp[fi]), xytext=(fi + (8 if fi < 30 else -18), fresp[fi] * 0.8),
            fontsize=7.5, arrowprops=dict(arrowstyle="-|>", lw=0.7, color=lm.INK))
# (c) recovery
ax = axes[1, 0]
rk = np.arange(1, n + 1)
ax.plot(rk, rec_sae, color=A, lw=1.7)
ax.plot(rk, rec_pca, color=lm.BLUE, lw=1.4)
ax.plot(rk, rec_neur, color=lm.GRAY, lw=1.4)
ax.text(2, 1.01, "SAE latents", color=A, fontsize=7.5, va="bottom")
ax.text(47, 0.66, "PCA directions", color=lm.BLUE, fontsize=7.5, ha="right")
ax.text(2, 0.30, "neurons", color="#666", fontsize=7.5)
ax.set_ylim(0, 1.12)
ax.set_title("(c) how well is each feature found?", fontsize=8.5, loc="left")
ax.set_xlabel("true features, best to worst", fontsize=7.5)
ax.set_ylabel("best cosine", fontsize=7.5)
ax.tick_params(labelsize=7)
# (d) the sparsity / accuracy trade-off
ax = axes[1, 1]
L0s = [r["l0"] for _, r in sweep]; fv = [r["fvu"] for _, r in sweep]
ax.plot(L0s, fv, "-o", color=lm.CORAL, ms=4, lw=1.4)
for lam, r in sweep:
    ax.text(r["l0"] + 0.4, r["fvu"] + 0.035, f"$\\lambda={lam:g}$", fontsize=7, color="#555")
ax.axvline(n * PACT, color=lm.GRAY, lw=0.7, ls=":")
ax.text(n * PACT - 0.25, 0.02, "true number active", fontsize=7, color="#666",
        rotation=90, ha="right", va="bottom")
ax.set_title("(d) sparser codes, worse fit", fontsize=8.5, loc="left")
ax.set_xlabel("active latents per input ($L_0$)", fontsize=7.5)
ax.set_ylabel("variance unexplained", fontsize=7.5)
ax.set_xlim(0, max(L0s) * 1.25); ax.set_ylim(0, max(fv) * 1.18)
ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch08_sae")
