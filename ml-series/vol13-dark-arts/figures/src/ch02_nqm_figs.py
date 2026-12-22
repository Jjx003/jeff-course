"""Ch02 figures computed from the noisy quadratic model (exact expectations or seeded simulation).

Produces ch02_nqm_bowl, ch02_nqm_ucurve, ch02_nqm_batch, ch02_nqm_valley, ch02_nqm_schedules, ch02_nqm_peak.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lmstyle as lm  # noqa: E402
import ch02_nqm_common as Q  # noqa: E402

lm.setup(accent="9A6B12")
A = lm.ACCENT


# ---------------------------------------------------------------------------
def fig_bowl():
    """One direction: theta <- theta - a (h theta + noise)."""
    h, c, B, th0, T = 1.0, 1.0, 1, 4.0, 160
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(T)
    runs = [("small step, $\\eta=0.05$", 0.05, lm.BLUE), ("large step, $\\eta=0.6$", 0.6, lm.CORAL)]
    fig, axs = lm.figure("wide", aspect=0.36, ncols=2)
    ax = axs[0]
    for lab, a, col in runs:
        th = [th0]
        for t in range(T):
            th.append(th[-1] - a * (h * th[-1] + np.sqrt(c / B) * noise[t]))
        sd = np.sqrt(a * c / (B * h * (2 - a * h)))
        ax.axhspan(-sd, sd, color=col, alpha=0.10, lw=0)
        ax.plot(th, color=col, lw=1.2)
    ax.axhline(0, color=lm.GRAY, lw=0.6, ls=":")
    ax.set_xlabel("step $t$"); ax.set_ylabel("position $\\theta_t$")
    ax.set_title("(a) one noisy run each", loc="left")
    ax.text(22, 3.3, "large step: arrives fast,\nthen rattles around", color=lm.CORAL, fontsize=8)
    ax.text(75, -2.95, "small step: still on its way,\nbut sits quietly", color=lm.BLUE, fontsize=8)
    ax.set_ylim(-3.2, 4.6)

    ax = axs[1]
    t = np.arange(T + 1)
    for lab, a, col in runs:
        floor = a * c / (2 * B * (2 - a * h))
        m = (1 - a * h) ** (2 * t) * (th0 ** 2 - 2 * floor / h) + 2 * floor / h
        ax.plot(t, 0.5 * h * m, color=col, label=lab)
        ax.axhline(floor, color=col, lw=0.7, ls="--")
    # big then small
    lrs = np.where(np.arange(T) < 60, 0.6, 0.05)
    m = [th0 ** 2]
    for a in lrs:
        m.append((1 - a * h) ** 2 * m[-1] + a * a * c / B)
    ax.plot(t, 0.5 * h * np.array(m), color=A, lw=1.6, label="large, then small")
    ax.set_yscale("log")
    ax.set_xlabel("step $t$"); ax.set_ylabel("expected loss")
    ax.set_title("(b) the average over many runs", loc="left")
    ax.text(112, 0.27, "floor 0.21", color=lm.CORAL, fontsize=7.5)
    ax.text(112, 0.016, "floor 0.013", color=lm.BLUE, fontsize=7.5)
    ax.text(8, 0.6, "large", color=lm.CORAL, fontsize=7.5)
    ax.text(40, 0.55, "small", color=lm.BLUE, fontsize=7.5)
    lm.annotate(ax, "large, then small:\nbest of both", (72, 0.045), (88, 1.5), color=A)
    ax.set_ylim(2e-3, 12)
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_nqm_bowl")


# ---------------------------------------------------------------------------
def fig_ucurve():
    B, T = 8, 1000
    lrs = np.logspace(-3, np.log10(1.995), 300)
    tot, un, no = [], [], []
    for a in lrs:
        u, n = Q.parts_const(a, B, T)
        un.append(u); no.append(n); tot.append(u + n)
    tot, un, no = map(np.array, (tot, un, no))
    i = tot.argmin()
    fig, ax = lm.figure("text", aspect=0.6)
    ax.plot(lrs, un, color=lm.BLUE, lw=1.2, ls="--")
    ax.plot(lrs, no, color=lm.CORAL, lw=1.2, ls="--")
    ax.plot(lrs, tot, color=A, lw=2.0)
    ax.axvspan(2.0, 4.0, color=lm.GRAY, alpha=0.18, lw=0)
    ax.text(2.12, 0.012, "diverges\n($\\eta>2/h_{\\max}$)", fontsize=7.5, color=lm.INK, rotation=90, va="bottom")
    ax.plot(lrs[i], tot[i], "o", color=A, ms=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-3, 3.5); ax.set_ylim(8e-3, 6)
    ax.set_xlabel("learning rate $\\eta$ (constant)"); ax.set_ylabel("expected loss after 1000 steps")
    ax.text(1.3e-3, 0.55, "unfinished descent", color=lm.BLUE, fontsize=8)
    ax.text(0.075, 0.0105, "noise floor", color=lm.CORAL, fontsize=8)
    ax.text(lrs[i], tot[i] * 1.6, f"best $\\eta\\approx{lrs[i]:.2f}$", color=A, fontsize=8, ha="center")
    lm.annotate(ax, "total", (0.02, float(np.interp(0.02, lrs, tot))), (0.04, 2.4), color=A)
    fig.tight_layout()
    lm.save(fig, __file__, "ch02_nqm_ucurve")
    return lrs[i]


# ---------------------------------------------------------------------------
def steps_needed(B, targets, lrs, tgrid):
    """For each target: fewest steps (over constant LRs) to reach it, and the LR that does."""
    best = {tg: (np.inf, np.nan) for tg in targets}
    for a in lrs:
        L = Q.loss_const(a, B, tgrid)
        for tg in targets:
            ok = np.nonzero(L <= tg)[0]
            if len(ok) and tgrid[ok[0]] < best[tg][0]:
                best[tg] = (tgrid[ok[0]], a)
    return best


def fig_batch():
    Bs = 2.0 ** np.arange(0, 13)
    lrs = np.logspace(-3, np.log10(1.98), 90)
    tgrid = np.unique(np.round(np.logspace(0, 5.2, 420)).astype(int))
    targets = [(0.5, lm.BLUE), (0.2, lm.PURPLE), (0.1, A)]
    fig, axs = lm.figure("wide", aspect=0.38, ncols=2)
    out = {}
    res = [steps_needed(B, [t for t, _ in targets], lrs, tgrid) for B in Bs]
    for tgt, col in targets:
        S, Abest = zip(*[r[tgt] for r in res])
        S, Abest = np.array(S, float), np.array(Abest)
        out[tgt] = (S, Abest)
        Smin, Emin = S.min(), (S * Bs).min()
        Bc = Emin / Smin
        axs[0].plot(Bs, S, "o-", color=col, ms=3, lw=1.4)
        keep = Bs <= 4 * Bc
        axs[0].plot(Bs[keep], Emin / Bs[keep], ls=":", color=col, lw=0.9)
        axs[0].plot([Bc], [float(np.interp(np.log(Bc), np.log(Bs), S))], "D", color=col, ms=5, mfc="white")
        axs[0].text(Bs[-1] * 1.15, S[-1], f"loss {tgt}", color=col, fontsize=7.5, va="center")
        axs[1].plot(Bs, Abest, "o-", color=col, ms=3, lw=1.4)
    ax = axs[0]
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("batch size $B$"); ax.set_ylabel("steps to reach target loss")
    ax.set_title("(a) steps needed", loc="left")
    ax.set_xlim(0.8, 2 ** 15); ax.set_ylim(40, 4e4)
    ax.text(2 ** 8.3, 4000, "dotted: perfect scaling\n(double $B$, halve steps)\n$\\diamond$: critical batch", fontsize=7.5, color=lm.INK)
    ax = axs[1]
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.axhline(2.0, color=lm.GRAY, ls="--", lw=0.8)
    ax.text(1.2, 2.25, "stability limit $2/h_{\\max}$", fontsize=7.5, color=lm.GRAY)
    ax.plot(Bs[:6], out[0.1][1][0] * Bs[:6], ls=":", color=lm.INK, lw=0.9)
    ax.text(2.0, 0.035, "slope 1:\n$\\eta^\\star\\propto B$", fontsize=7.5)
    ax.set_xlabel("batch size $B$"); ax.set_ylabel("best constant learning rate")
    ax.set_title("(b) the best learning rate", loc="left")
    ax.set_ylim(0.02, 3.5)
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_nqm_batch")
    return out


# ---------------------------------------------------------------------------
def fig_valley():
    """2-D noisy quadratic: steep across, shallow along. Constant LR then cooldown."""
    h = np.array([0.004, 1.0])      # (along the valley, across it)
    c = h.copy()
    a0, T, cd, B = 0.9, 700, 175, 1
    lrs = np.concatenate([np.full(T - cd, a0), a0 * (1 - np.arange(1, cd + 1) / cd)])
    rng = np.random.default_rng(11)
    th = np.array([9.0, 2.5]); path = [th.copy()]
    for a in lrs:
        th = th - a * (h * th + np.sqrt(c / B) * rng.standard_normal(2))
        path.append(th.copy())
    path = np.array(path)
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2, gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    X, Y = np.meshgrid(np.linspace(-3, 11, 300), np.linspace(-3.6, 3.6, 200))
    Z = 0.5 * (h[0] * X ** 2 + h[1] * Y ** 2)
    ax.contourf(X, Y, Z, levels=np.linspace(0, 6.5, 14), cmap=lm.cmap(), alpha=0.55)
    ax.contour(X, Y, Z, levels=np.linspace(0, 6.5, 14), colors="white", linewidths=0.4)
    s = T - cd
    ax.plot(path[:s + 1, 0], path[:s + 1, 1], color=lm.BLUE, lw=0.5, alpha=0.8)
    ax.plot(path[s:, 0], path[s:, 1], color=lm.CORAL, lw=0.9)
    ax.plot(*path[0], "o", color=lm.INK, ms=4); ax.text(path[0, 0] + 0.2, path[0, 1] + 0.25, "start", fontsize=7.5)
    ax.plot(0, 0, "*", color=lm.INK, ms=8)
    ax.set_xlabel("$\\theta_1$: along the valley (curvature 0.004)")
    ax.set_ylabel("$\\theta_2$: across (curv. 1)")
    ax.set_title("(a) one run: rattle, then settle", loc="left")
    ax.text(5.2, -3.3, "constant $\\eta$", color=lm.BLUE, fontsize=8)
    ax.text(-2.8, -3.3, "cooldown", color=lm.CORAL, fontsize=8)
    ax.set_xlim(-3, 11); ax.set_ylim(-3.6, 3.6)

    ax = axs[1]
    m = np.array([np.r_[path[0] ** 2]])
    m_al, m_ac = [path[0, 0] ** 2], [path[0, 1] ** 2]
    for a in lrs:
        m_al.append((1 - a * h[0]) ** 2 * m_al[-1] + a * a * c[0] / B)
        m_ac.append((1 - a * h[1]) ** 2 * m_ac[-1] + a * a * c[1] / B)
    t = np.arange(T + 1)
    la, lc = 0.5 * h[0] * np.array(m_al), 0.5 * h[1] * np.array(m_ac)
    ax.plot(t, la, color=lm.GREEN, lw=1.4)
    ax.plot(t, lc, color=lm.PURPLE, lw=1.4)
    ax.plot(t, la + lc, color=A, lw=2.0)
    ax.axvspan(T - cd, T, color=lm.CORAL, alpha=0.08, lw=0)
    ax.set_yscale("log"); ax.set_ylim(3e-3, 5)
    ax.set_xlabel("step"); ax.set_ylabel("expected loss")
    ax.set_title("(b) where the loss lives", loc="left")
    ax.text(40, 1.4, "total", color=A, fontsize=8)
    lm.annotate(ax, "across: pinned at\nthe noise floor", (330, 0.45), (230, 0.09), color=lm.PURPLE)
    ax.text(15, 0.0036, "along: slow, steady progress", color=lm.GREEN, fontsize=7.5)
    ax.text(T - cd + 8, 1.6, "cool-\ndown", color=lm.CORAL, fontsize=7.5)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch02_nqm_valley")


# ---------------------------------------------------------------------------
def fig_schedules():
    B, T, peak = 8, 2000, 1.0
    names = [("constant", lm.GRAY), ("cosine", lm.BLUE), ("linear", lm.GREEN), ("wsd", A)]
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2)
    finals = {}
    for nm, col in names:
        lrs = Q.schedule(nm, peak, T)
        L = Q.loss_sched(lrs, B)
        finals[nm] = L[-1]
        lab = "WSD" if nm == "wsd" else nm
        axs[0].plot(np.arange(T + 1), L, color=col, lw=1.6 if nm == "wsd" else 1.3)
        axs[0].text(T * 1.01, L[-1] * {"wsd": 1.2, "linear": 0.98, "cosine": 0.76, "constant": 1.0}[nm],
                    lab, color=col, fontsize=7.5, va="center")
    ax = axs[0]
    ax.set_yscale("log"); ax.set_ylim(0.04, 4)
    ax.set_xlabel("step"); ax.set_ylabel("expected loss")
    ax.set_title("(a) four schedules, same peak $\\eta$", loc="left")
    ax.set_xlim(0, T * 1.13)
    # decomposition for WSD
    hi = (Q.h > 0.05).astype(float)
    lrs = Q.schedule("wsd", peak, T)
    Lhi = Q.loss_sched(lrs, B, mask=hi)
    Llo = Q.loss_sched(lrs, B, mask=1 - hi)
    ax = axs[1]
    t = np.arange(T + 1)
    ax.plot(t, Lhi, color=lm.PURPLE, lw=1.4)
    ax.plot(t, Llo, color=lm.GREEN, lw=1.4)
    ax.plot(t, Lhi + Llo, color=A, lw=2.0)
    ax.axvspan(0.8 * T, T, color=lm.CORAL, alpha=0.08, lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.01, 4)
    ax.set_xlabel("step"); ax.set_ylabel("expected loss")
    ax.set_title("(b) inside the WSD run", loc="left")
    ax.text(60, 0.075, "steep directions ($h>0.05$)", color=lm.PURPLE, fontsize=7.5)
    ax.text(60, 1.6, "shallow directions", color=lm.GREEN, fontsize=7.5)
    ax.text(0.8 * T + 20, 2.2, "cooldown", color=lm.CORAL, fontsize=7.5)
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_nqm_schedules")
    return finals


def fig_peak():
    """Final expected loss against the peak learning rate, for each schedule."""
    B, T = 8, 2000
    peaks = np.geomspace(0.02, 1.95, 80)
    names = [("constant", lm.GRAY), ("cosine", lm.BLUE), ("linear", lm.GREEN), ("wsd", A)]
    fig, ax = lm.figure("text", aspect=0.56)
    out = {}
    for nm, col in names:
        F = np.array([Q.loss_sched(Q.schedule(nm, pk, T), B)[-1] for pk in peaks])
        ax.plot(peaks, F, color=col, lw=1.8 if nm == "wsd" else 1.3, ls="--" if nm == "linear" else "-")
        i = int(np.argmin(F)); ax.plot(peaks[i], F[i], "o", color=col, ms=4)
        out[nm] = (float(peaks[i]), float(F[i]))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.02, 2.0); ax.set_ylim(0.04, 1.5)
    ax.axvspan(0.02, 0.47, color=lm.GRAY, alpha=0.08, lw=0)
    ax.text(0.025, 0.05, "peak too low:\nconstant beats\ncosine", color=lm.INK, fontsize=7.5, va="bottom")
    ax.text(1.25, 0.9, "constant", color=lm.GRAY, fontsize=7.5, ha="right")
    ax.text(0.065, 0.95, "cosine (linear, dashed, on top of it)", color=lm.BLUE, fontsize=7.5)
    ax.text(0.042, 0.42, "WSD", color=A, fontsize=7.5)
    ax.set_xlabel("peak learning rate $\\eta_{\\mathrm{peak}}$")
    ax.set_ylabel("expected loss after 2000 steps")
    fig.tight_layout()
    lm.save(fig, __file__, "ch02_nqm_peak")
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["bowl", "ucurve", "batch", "valley", "schedules", "peak"]
    if "bowl" in which:
        fig_bowl()
    if "ucurve" in which:
        print("best const lr (U-curve):", fig_ucurve())
    if "batch" in which:
        for k, (S, a) in fig_batch().items():
            print("target", k, "steps", S.astype(int).tolist(), "lr", np.round(a, 3).tolist())
    if "valley" in which:
        fig_valley()
    if "schedules" in which:
        print(fig_schedules())
    if "peak" in which:
        print(fig_peak())
