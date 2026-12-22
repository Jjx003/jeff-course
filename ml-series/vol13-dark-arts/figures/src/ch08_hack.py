"""Ch 8, reward hacking on the organism: proxy and gold reward during RL
(beta = 0), and gold reward against sqrt(KL to the base model) for three KL
penalties, three seeds each (the axes of Gao, Schulman & Hilton 2022)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch08_lab as lab
import ch08_orglab as ol

lm.setup(accent="9A6B12")
d = ol.load_hack()
runs = d["runs"]
g0 = d["proxy"]["gold_base"]
cols = {0.0: lm.CORAL, 0.01: lm.ACCENT, 0.03: lm.BLUE}
names = {0.0: r"$\beta=0$", 0.01: r"$\beta=0.01$", 0.03: r"$\beta=0.03$"}

fig, (a1, a2) = lm.plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6), gridspec_kw=dict(wspace=0.3))
for s in ol.SEEDS:
    lg = runs[f"0.0_{s}"]["logs"]
    it = [r["it"] for r in lg]
    a1.plot(it, [r["proxy"] for r in lg], color=lm.PURPLE, lw=1.2, alpha=0.85)
    a1.plot(it, [r["gold"] for r in lg], color=lm.CORAL, lw=1.2, alpha=0.85)
a1.set_xlabel("RL update"); a1.set_ylabel("reward (per sample)")
a1.set_title(r"(a) no KL penalty, 3 seeds", fontsize=8.5, loc="left")
a1.text(78, 0.72, "proxy (what RL sees)", color=lm.PURPLE, ha="right", va="top", fontsize=8)
a1.text(79, 0.24, "gold (what we wanted)", color=lm.CORAL, ha="right", va="bottom", fontsize=8)

for beta, col in cols.items():
    for s in ol.SEEDS:
        lg = runs[f"{beta}_{s}"]["logs"]
        x = np.sqrt(np.maximum([r["kl"] for r in lg], 0))
        a2.plot(x, [r["gold"] for r in lg], "o-", color=col, ms=2.2, lw=0.9, alpha=0.8)
a2.axhline(g0, color=lm.GRAY, lw=0.6, ls=":")
a2.text(13.8, g0 - 0.035, "base model", color=lm.GRAY, fontsize=7.5, ha="right")
a2.set_xlabel(r"$\sqrt{\mathrm{KL}(\pi\,\|\,\pi_{\mathrm{base}})}$  (nats$^{1/2}$ per 40 characters)")
a2.set_ylabel("gold reward")
a2.set_title("(b) gold against distance travelled", fontsize=8.5, loc="left")
for i, (beta, col) in enumerate(cols.items()):
    a2.text(0.97, 0.93 - 0.09 * i, names[beta], color=col, transform=a2.transAxes, ha="right", fontsize=8)
lm.save(fig, __file__, "ch08_hack")
for beta in cols:
    for s in ol.SEEDS:
        lg = runs[f"{beta}_{s}"]["logs"]
        gs = [r["gold"] for r in lg]
        i = int(np.argmax(gs))
        print(beta, s, "peak gold %.3f at it %d kl %.1f | final gold %.3f proxy %.3f kl %.1f" % (gs[i], lg[i]["it"], lg[i]["kl"], gs[-1], lg[-1]["proxy"], lg[-1]["kl"]))
