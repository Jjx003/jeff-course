"""Ch 8: sampler/learner mismatch on the organism. A bfloat16 copy of the
model samples; the float32 model scores. Per-token log ratios are tiny, but
the sequence-level log ratio is their sum and spreads like sqrt(length)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab

lm.setup(accent="9A6B12")
d = lab.cached("bf16", lambda: __import__("ch08_orglab").exp_bf16())
bf = d["bfloat16"]
fig, (a1, a2) = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(wspace=0.32))
t = np.array(bf["tok_logratio"])
a1.hist(t, bins=np.linspace(-0.15, 0.15, 61), color=lm.ACCENT, alpha=0.85)
a1.set_xlabel(r"per-token $\log \pi_{\mathrm{fp32}}(x_t) - \log \mu_{\mathrm{bf16}}(x_t)$")
a1.set_ylabel("tokens")
a1.set_title("(a) one character at a time", fontsize=8.5, loc="left")
a1.text(0.98, 0.95, f"typical size\n{np.abs(t).mean():.3f}\n\n(float32\nsampler:\n$<10^{{-5}}$)",
        transform=a1.transAxes, ha="right", va="top", fontsize=7.5)
Ls = np.arange(1, 41)
s = np.array(bf["seq_std"])
s1 = s[-1] / np.sqrt(40)
a2.loglog(Ls, s, "o", color=lm.ACCENT, ms=2.6)
Lx = np.logspace(0, 4, 50)
a2.loglog(Lx, s1 * np.sqrt(Lx), color=lm.GRAY, lw=1, ls="--")
a2.set_xlabel("sequence length $L$ (tokens)")
a2.set_ylabel(r"spread (std) of $\log w$")
a2.set_title("(b) a whole sequence", fontsize=8.5, loc="left")
a2.text(1.3, 0.2, "measured\n(40 characters)", color=lm.ACCENT, fontsize=7.5)
a2.text(300, 0.25, r"$\propto\sqrt{L}$, extrapolated", color=lm.GRAY, fontsize=7.5, rotation=17)
for L in (1000, 10000):
    sd = s1 * np.sqrt(L)
    a2.plot([L], [sd], "o", color=lm.CORAL, ms=4)
    span = np.exp(2 * 1.96 * sd)            # max/min ratio of the middle 95% of w
    lab_ = f"middle 95% of $w$:\nfactor {span:.0f}" if span < 1000 else f"middle 95% of $w$:\nfactor {span/1e5:.0f}$\\times10^5$"
    a2.text(L / 1.35, sd * 1.12, lab_, fontsize=7.5, color=lm.CORAL, ha="right", va="bottom")
a2.set_ylim(0.02, 8)
lm.save(fig, __file__, "ch08_ratios")
print(s1, s1*np.sqrt(1000), s1*np.sqrt(10000))
