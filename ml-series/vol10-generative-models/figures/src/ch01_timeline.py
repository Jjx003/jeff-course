"""Chapter 1: a timeline of generative modelling, one lane per family
(Figure ch01_timeline).  Years are publication (or first preprint) years
of the named papers/systems (Sora: its February 2024 announcement);
the axis is broken between 2009 and 2013, where nothing is marked.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
LANES = [
    ("autoregressive", lm.BLUE, [(1948, "Shannon's\nrandom text", 0), (2016, "PixelRNN,\nWaveNet", 0),
                                 (2018, "GPT", 0), (2020, "GPT-3", 0), (2022.9, "ChatGPT", 0)]),
    ("energy-based", lm.GOLD, [(1985, "Boltzmann\nmachine", 0), (2006, "deep belief\nnets", 0)]),
    ("latent variable", lm.GREEN, [(1995, "Helmholtz\nmachine", 0), (2013.9, "VAE", 0), (2017, "VQ-VAE", 0)]),
    ("adversarial", lm.CORAL, [(2014.5, "GAN", 0), (2015.9, "DCGAN", 0), (2017.1, "WGAN", 1), (2018.95, "StyleGAN", 0)]),
    ("flows", lm.PURPLE, [(2014.8, "NICE", 0), (2016.4, "RealNVP", 0), (2018.5, "Glow", 0)]),
    ("diffusion &\nflow matching", lm.ACCENT, [(2015.2, "Sohl-Dickstein\net al.", 0), (2019.5, "score\nmodels", 1),
                                              (2020.5, "DDPM", 0), (2022.3, "Stable Diffusion,\nDALL$\\cdot$E 2", 1),
                                              (2022.8, "flow\nmatching", 0), (2024.1, "Sora\n(video)", 0)]),
]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.15, 2.6], wspace=0.04))
a1.set_xlim(1942, 2009.5); a2.set_xlim(2012.6, 2025.2)
n = len(LANES)
for i, (name, col, evs) in enumerate(LANES):
    y = n - 1 - i
    for ax in (a1, a2):
        ax.axhline(y, color=col, lw=0.8, alpha=0.35)
    a1.text(1940, y, name, ha="right", va="center", fontsize=7.5, color=col, linespacing=1.0, fontweight="bold")
    for yr, lab, below in evs:
        ax = a1 if yr < 2010 else a2
        ax.plot(yr, y, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
        ax.text(yr - {1985: 5, 2006: 3.5, 2022.8: 0.2, 2024.1: -0.3}.get(yr, 0), y - 0.16 if below else y + 0.16, lab, ha="center", va="top" if below else "bottom",
                fontsize=7, color=lm.INK, linespacing=0.95)
for ax in (a1, a2):
    ax.set_ylim(-0.75, n - 0.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
a1.set_xticks([1950, 1970, 1990, 2005]); a2.set_xticks(range(2013, 2026, 2))
a1.tick_params(axis="x", labelsize=7.5); a2.tick_params(axis="x", labelsize=7.5)
# break marks
for ax, x in [(a1, 1.0), (a2, 0.0)]:
    ax.plot([x - 0.012, x + 0.012], [-0.04, 0.04], transform=ax.transAxes, color="#777777", lw=0.7, clip_on=False)
lm.save(fig, __file__, "ch01_timeline")
