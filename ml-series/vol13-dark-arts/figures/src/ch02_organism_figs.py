"""Ch02 figures from the organism experiments (cached JSON from ch02_experiments.py).

Produces ch02_lr_sweep, ch02_sensitivity, ch02_warmup, ch02_schedules_org,
ch02_batch_org, ch02_scaling, ch02_horizon. Run ch02_experiments.py first.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
A = lm.ACCENT
DATA = HERE.parent / "data"
DEFAULT_LR = 3e-3


def load(name):
    p = DATA / f"ch02_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def sweep_runs():
    runs = []
    for s in (0, 1):
        d = load(f"sweep_s{s}")
        if d:
            for r in d:
                r["run"].setdefault("seed", s)
                runs.append(r)
    return runs


def by_lr(runs):
    out = {}
    for r in runs:
        out.setdefault(round(r["run"]["lr"], 8), []).append(r)
    return dict(sorted(out.items()))


def smooth(y, k=3):
    y = np.asarray(y, float)
    if k <= 1:
        return y
    pad = np.r_[np.full(k // 2, y[0]), y, np.full(k // 2, y[-1])]
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def fitted_opt(lrs, losses):
    """Vertex of the quadratic in log(lr) through the best grid point and its neighbours."""
    lrs, losses = np.asarray(lrs), np.asarray(losses)
    i = int(np.nanargmin(losses))
    i = min(max(i, 1), len(lrs) - 2)
    x = np.log(lrs[i - 1:i + 2]); y = losses[i - 1:i + 2]
    a, b, c = np.polyfit(x, y, 2)
    xv = -b / (2 * a)
    return float(np.exp(xv)), float(c - b * b / (4 * a))


# ---------------------------------------------------------------------------
def fig_sweep():
    g = by_lr(sweep_runs())
    lrs = np.array(list(g))
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2)
    ax = axs[0]
    means = []
    for lr, rs in g.items():
        v = [r["final_val"] for r in rs if not r["diverged"]]
        for r in rs:
            ax.plot(lr, r["final_val"], "o", color=A, ms=3.2, alpha=0.55, mec="none")
        means.append(np.mean(v) if v else np.nan)
    means = np.array(means)
    ax.plot(lrs, means, color=A, lw=1.5)
    ax.set_xscale("log")
    ax.axvline(DEFAULT_LR, color=lm.GRAY, ls=":", lw=0.9)
    ax.text(DEFAULT_LR * 1.08, np.nanmax(means) - 0.01, "default", color=lm.GRAY, fontsize=7.5, va="top")
    ib = int(np.nanargmin(means))
    ax.plot(lrs[ib], means[ib], "o", ms=7, mfc="none", mec=lm.INK, mew=0.9)
    ax.set_xlabel("peak learning rate $\\eta$"); ax.set_ylabel("final validation loss (nats/char)")
    ax.set_title("(a) the sweep (2 seeds per point)", loc="left")
    # annotate the split point
    r12 = g[round(1.2e-2, 8)]
    v12 = sorted(r["final_val"] for r in r12)
    lm.annotate(ax, "two seeds,\ntwo fates", (1.2e-2 * 1.08, v12[1] - 0.01), (2.2e-2, 2.25), color=lm.INK)
    ax.text(5e-4, 2.33, "gentle", color=lm.GRAY, fontsize=8, rotation=-20)
    ax.text(1.6e-2, 2.15, "steep", color=lm.GRAY, fontsize=8, rotation=62)
    ax = axs[1]
    pick = [(7.5e-4, 0, lm.BLUE, "7.5e-4"), (6e-3, 0, A, "6e-3"), (1.2e-2, 0, lm.PURPLE, "1.2e-2 (seed 0)"),
            (1.2e-2, 1, lm.PURPLE, "1.2e-2 (seed 1)"), (9.6e-2, 0, lm.CORAL, "9.6e-2")]
    for lr, sd, col, lab in pick:
        r = [r for r in g[round(lr, 8)] if r["run"]["seed"] == sd][0]
        y = smooth(np.array(r["train_mean"]), 3); x = (np.arange(len(y)) + 0.5) * r["every"]
        ax.plot(x, y, color=col, lw=1.3, ls="--" if sd == 1 else "-")
        dy = {"6e-3": 0.045, "1.2e-2 (seed 0)": -0.045, "7.5e-4": 0.045, "1.2e-2 (seed 1)": -0.045}.get(lab, 0)
        ax.text(x[-1] + 10, y[-1] + dy, lab, color=col, fontsize=7.2, va="center")
    ax.set_ylim(1.9, 3.4)
    ax.set_xlim(0, 600)
    ax.set_xlabel("step"); ax.set_ylabel("training loss (10-step means)")
    ax.set_title("(b) training curves", loc="left")
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_lr_sweep")
    return dict(lrs=lrs.tolist(), means=means.tolist(), best=float(lrs[ib]),
                fitted=fitted_opt(lrs, means))


# ---------------------------------------------------------------------------
KNOB_LABEL = {"lr": "peak learning rate", "init_std": "init. scale (std)", "weight_decay": "weight decay",
              "grad_clip": "clip threshold", "warmup": "warmup removed"}


def default_by_seed():
    g = by_lr(sweep_runs())
    out = {r["run"]["seed"]: r["final_val"] for r in g[round(DEFAULT_LR, 8)]}
    m4 = load("misc4") or []
    for r in m4:
        if set(r["run"]) == {"seed"}:
            out[r["run"]["seed"]] = r["final_val"]
    return out


def fig_sensitivity():
    g = by_lr(sweep_runs())
    base = default_by_seed()
    m3 = (load("misc3") or []) + [r for r in (load("misc4") or []) if "init_std" in r["run"]]
    m2 = load("misc2") or []
    rows = []   # (knob, [(seed, delta_div4, delta_x4)]) ; warmup: delta in div4 slot
    lr_pts = []
    for sd in sorted(base):
        lo = [r["final_val"] for r in g.get(round(DEFAULT_LR / 4, 8), []) if r["run"]["seed"] == sd]
        hi = [r["final_val"] for r in g.get(round(DEFAULT_LR * 4, 8), []) if r["run"]["seed"] == sd]
        if lo and hi:
            lr_pts.append((sd, lo[0] - base[sd], hi[0] - base[sd]))
    rows.append(("lr", lr_pts))
    for k, (vlo, vhi) in (("init_std", (0.005, 0.08)), ("weight_decay", (0.025, 0.4)), ("grad_clip", (0.25, 4.0))):
        pts = []
        for sd in sorted(base):
            lo = [r["final_val"] for r in m3 if r["run"].get(k) == vlo and r["run"]["seed"] == sd]
            hi = [r["final_val"] for r in m3 if r["run"].get(k) == vhi and r["run"]["seed"] == sd]
            if lo and hi:
                pts.append((sd, lo[0] - base[sd], hi[0] - base[sd]))
        rows.append((k, pts))
    wpts = []
    for sd in sorted(base):
        nw = [r["final_val"] for r in m2 if r["run"].get("warmup") == 0.0 and abs(r["run"]["lr"] - DEFAULT_LR) < 1e-9
              and r["run"]["seed"] == sd]
        if nw:
            wpts.append((sd, nw[0] - base[sd], None))
    rows.append(("warmup", wpts))

    fig, ax = lm.figure("text", aspect=0.50)
    spread = 0.06
    ax.axvspan(-spread, spread, color=lm.GRAY, alpha=0.16, lw=0)
    ax.axvline(0, color=lm.GRAY, lw=0.8)
    ys = np.arange(len(rows))[::-1].astype(float)
    for y, (k, pts) in zip(ys, rows):
        for j, (sd, dlo, dhi) in enumerate(pts):
            yy = y + (j - (len(pts) - 1) / 2) * 0.16
            filled = sd == 0
            if dhi is None:
                ax.plot(dlo, yy, "D", color=lm.GRAY, ms=4.6 if filled else 4, mfc=lm.GRAY if filled else "white", mew=1.0)
                continue
            ax.plot([dlo, dhi], [yy, yy], color=lm.GRAY, lw=0.6, alpha=0.6, zorder=1)
            ax.plot(dlo, yy, "o", color=lm.BLUE, ms=5 if filled else 4.2, mfc=lm.BLUE if filled else "white", mew=1.0, zorder=2)
            ax.plot(dhi, yy, "s", color=lm.CORAL, ms=4.8 if filled else 4, mfc=lm.CORAL if filled else "white", mew=1.0, zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels([KNOB_LABEL[k] for k, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("change in final validation loss vs. the default run (nats/char)")
    ax.text(0, len(rows) - 0.45, "seed-to-seed\nspread", color=lm.GRAY, fontsize=7, ha="center", va="bottom")
    ax.plot([], [], "o", color=lm.BLUE, ms=4.5, label="$\\div 4$")
    ax.plot([], [], "s", color=lm.CORAL, ms=4.5, label="$\\times 4$")
    ax.plot([], [], "o", color=lm.INK, ms=4, mfc="white", label="other seeds (hollow)")
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=1, handletextpad=0.3)
    for xt, xa, lab in ((-0.10, -0.25, "better"), (0.10, 0.25, "worse")):
        ax.annotate(lab, xy=(xa, -0.42), xytext=(xt, -0.42), color=lm.GRAY, fontsize=7, va="center",
                    ha="right" if xt < 0 else "left",
                    arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.7, shrinkA=1, shrinkB=1))
    ax.set_xlim(-0.3, 0.34)
    fig.tight_layout()
    lm.save(fig, __file__, "ch02_sensitivity")
    return dict(rows=rows, base=base)


# ---------------------------------------------------------------------------
def fig_warmup():
    g = by_lr(sweep_runs())
    m2 = load("misc2")
    nw = [r for r in m2 if r["run"].get("warmup") == 0.0]
    w10 = [r for r in m2 if r["run"].get("warmup") == 0.1]
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2)
    ax = axs[0]
    lr = 1.2e-2
    curves = [([r for r in g[round(lr, 8)] if r["run"]["seed"] == 0][0], A, "-", "2% warmup"),
              ([r for r in nw if abs(r["run"]["lr"] - lr) < 1e-12 and r["run"]["seed"] == 0][0], lm.CORAL, "-", "no warmup"),
              ([r for r in w10 if r["run"]["seed"] == 0][0], lm.GREEN, "-", "10% warmup")]
    for r, col, ls, lab in curves:
        h = np.array(r["head_train"]); x = np.arange(1, len(h) + 1)
        ax.plot(x, smooth(h, 5), color=col, lw=1.3, ls=ls, clip_on=False)
    ax.axhline(np.log(49), color=lm.GRAY, ls=":", lw=0.8)
    ax.text(148, np.log(49) + 0.03, "uniform guess, $\\ln 49$", color=lm.GRAY, fontsize=7.2, ha="right", va="bottom")
    ax.axhline(3.089, color=lm.GRAY, ls="--", lw=0.6)
    ax.text(148, 3.089 + 0.03, "letter frequencies only", color=lm.GRAY, fontsize=7.2, ha="right", va="bottom")
    ax.text(152, 2.66, "none", color=lm.CORAL, fontsize=7.5, va="center")
    ax.text(152, 2.55, "2%", color=A, fontsize=7.5, va="center")
    ax.text(152, 2.47, "10%", color=lm.GREEN, fontsize=7.5, va="center")
    ax.set_ylim(2.4, 4.1); ax.set_xlim(0, 150)
    ax.set_xlabel("step"); ax.set_ylabel("training loss (5-step means)")
    ax.set_title("(a) first 150 steps at $\\eta=1.2\\times10^{-2}$, seed 0", loc="left")
    ax = axs[1]
    lrs = np.array(list(g)); means = np.array([np.mean([r["final_val"] for r in rs]) for rs in g.values()])
    keep = lrs <= 2.5e-2
    ax.plot(lrs[keep], means[keep], "-", color=A, lw=1.3)
    for lr_, rs in g.items():
        if lr_ <= 2.5e-2:
            for r in rs:
                ax.plot(lr_, r["final_val"], "o", color=A, ms=3.4, alpha=0.6, mec="none")
    for r in nw:
        ax.plot(r["run"]["lr"] * 1.07, r["final_val"], "D", color=lm.CORAL, ms=4.2, mfc="white", mew=1.0)
    for r in w10:
        ax.plot(r["run"]["lr"] * 0.93, r["final_val"], "^", color=lm.GREEN, ms=5, mew=0)
    ax.text(1.3e-3, 2.37, "2% warmup\n(the sweep)", color=A, fontsize=7.5)
    ax.text(1.0e-2, 2.5, "no warmup", color=lm.CORAL, fontsize=7.5, ha="right", va="center")
    ax.text(1.32e-2, 1.97, "10%", color=lm.GREEN, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("peak learning rate $\\eta$"); ax.set_ylabel("final validation loss")
    ax.set_title("(b) final loss, with and without warmup", loc="left")
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_warmup")
    return dict(nowarm=[(r["run"]["lr"], r["run"]["seed"], r["final_val"], max(r["head_train"])) for r in nw],
                w10=[(r["run"]["seed"], r["final_val"]) for r in w10])


# ---------------------------------------------------------------------------
def fig_schedules():
    g = by_lr(sweep_runs())
    m1 = load("misc1")
    m5 = load("misc5") or []
    runs = {"cosine": [r for r in g[round(DEFAULT_LR, 8)]]}
    for r in m1:
        runs.setdefault(r["run"]["schedule"], []).append(r)
    cols = {"constant": lm.GRAY, "cosine": lm.BLUE, "linear": lm.GREEN, "wsd": A}
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2)
    out = {}
    ax = axs[0]
    ax.axvspan(480, 600, color=lm.CORAL, alpha=0.08, lw=0)
    ends = {}
    for nm, rs in runs.items():
        Y = np.mean([r["train_mean"] for r in rs], axis=0)
        x = (np.arange(len(Y)) + 0.5) * rs[0]["every"]
        ys = smooth(Y, 5)
        ax.plot(x[2:-2], ys[2:-2], color=cols[nm], lw=1.7 if nm == "wsd" else 1.2, zorder=3 if nm == "wsd" else 2)
        ends[nm] = ys[-3]
        out[nm] = [r["final_val"] for r in rs]
    ax.text(603, (ends["cosine"] + ends["linear"]) / 2 + 0.01, "cosine", color=cols["cosine"], fontsize=7.5, va="bottom")
    ax.text(603, (ends["cosine"] + ends["linear"]) / 2 - 0.005, "linear", color=cols["linear"], fontsize=7.5, va="top")
    ax.text(603, ends["constant"] + 0.01, "constant", color=cols["constant"], fontsize=7.5, va="center")
    ax.text(603, ends["wsd"] - 0.01, "WSD", color=cols["wsd"], fontsize=7.5, va="center")
    ax.text(486, 2.62, "WSD\ncooldown", color=lm.CORAL, fontsize=7.2, va="top")
    ax.set_ylim(1.85, 2.65); ax.set_xlim(0, 660)
    ax.set_xlabel("step"); ax.set_ylabel("training loss (mean of 2 seeds)")
    ax.set_title("(a) peak $\\eta=3\\times10^{-3}$ (the default)", loc="left")
    ax = axs[1]
    lrs = np.array([l for l in g if 7e-4 < l < 3e-2])
    means = np.array([np.mean([r["final_val"] for r in g[l]]) for l in lrs])
    ax.plot(lrs, means, "-", color=lm.BLUE, lw=1.3)
    for l in lrs:
        for r in g[l]:
            ax.plot(l, r["final_val"], "o", color=lm.BLUE, ms=3, alpha=0.5, mec="none")
    ax.text(1.7e-3, 2.45, "cosine (the sweep)", color=lm.BLUE, fontsize=7.5, va="top")
    ax.text(2.7e-3, 2.07, "constant", color=lm.GRAY, fontsize=7.5, ha="right", va="center")
    ax.text(4.4e-3, 1.935, "WSD", color=A, fontsize=7.5, ha="center", va="center")
    for r in (load("misc2") or []):
        if r["run"].get("warmup") == 0.1:
            ax.plot(r["run"]["lr"], r["final_val"], "o", color=lm.BLUE, ms=4.2, mfc="white", mew=1.0)
    ax.text(1.35e-2, 2.02, "cosine,\n10% warmup", color=lm.BLUE, fontsize=7.2, ha="left", va="center")
    ax.text(2.85e-3, 2.17, "linear", color=lm.GREEN, fontsize=7.5, ha="right", va="center")
    pts = {}
    for r in m1:
        pts.setdefault(r["run"]["schedule"], {}).setdefault(DEFAULT_LR, []).append(r["final_val"])
    for r in m5:
        pts.setdefault(r["run"]["schedule"], {}).setdefault(r["run"]["lr"], []).append(r["final_val"])
    mk = {"constant": "s", "wsd": "D", "linear": "^"}
    sh = {"constant": 0.94, "wsd": 1.06, "linear": 1.0}
    for nm, d in pts.items():
        xs = sorted(d)
        ax.plot([x * sh[nm] for x in xs], [np.mean(d[x]) for x in xs], "-", color=cols[nm], lw=1.0)
        for x in xs:
            for v in d[x]:
                ax.plot(x * sh[nm], v, mk[nm], color=cols[nm], ms=4.2, mew=0)
        out[nm + "_by_lr"] = {str(x): d[x] for x in xs}
    ax.set_xscale("log")
    ax.set_xlim(6e-4, 3e-2); ax.set_ylim(1.9, 2.55)
    ax.set_xlabel("peak learning rate $\\eta$"); ax.set_ylabel("final validation loss")
    ax.set_title("(b) final loss against the peak", loc="left")
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_schedules_org")
    return out


# ---------------------------------------------------------------------------
def fig_batch():
    nz = load("noise2")
    bt, targets = load("batch2"), [2.6, 2.45, 2.35]
    if not bt:
        bt, targets = load("batch"), [2.9, 2.75, 2.6]
    fig, axs = lm.figure("wide", aspect=0.40, ncols=2)
    if nz:
        ax = axs[0]
        for sd, r, mk, ls in zip((0, 1), nz, ("o", "s"), ("-", "--")):
            st = np.array(r["step"]); bs = np.array(r["Bsimple"])
            ax.plot(st, bs, marker=mk, ls=ls, color=A, ms=3.5, lw=1.2, mfc="white" if mk == "s" else A,
                    label=f"seed {sd}")
        ax.axhline(32, color=lm.GRAY, lw=0.8, ls=":")
        ax.text(590, 28, "default batch (32)", color=lm.GRAY, fontsize=7.5, ha="right", va="top")
        ax.set_yscale("log"); ax.set_xlim(-10, 610)
        ax.set_xlabel("training step"); ax.set_ylabel("$\\mathcal{B}_{\\mathrm{simple}}$ (sequences)")
        ax.set_title("(a) the noise scale along a run", loc="left")
        ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    out = {}
    if bt:
        ax = axs[1]
        tg = 2.6
        Bs, S, E, Elo = [], [], [], []
        for r in bt:
            w = np.array(r["win_means"]); ok = np.nonzero(w < tg)[0]
            if len(ok):
                st = (ok[0] + 1) * r["win_steps"]
                Bs.append(r["B"]); S.append(st); E.append(st * r["B"]); Elo.append(ok[0] * r["win_steps"] * r["B"])
        Bs, S, E, Elo = map(np.array, (Bs, S, E, Elo))
        # least-squares fit of S = S_min (1 + B_crit / B), i.e. S = S_min + E_min / B
        Amat = np.c_[np.ones(len(Bs)), 1.0 / Bs]
        (smin, emin), *_ = np.linalg.lstsq(Amat, S.astype(float), rcond=None)
        bc = emin / smin
        bb = np.geomspace(3, 400, 200)
        ax.plot(smin * (1 + bc / bb) * bb, smin * (1 + bc / bb), color=lm.GRAY, lw=1.0, ls="--", zorder=1)
        ax.axhline(smin, color=lm.GRAY, lw=0.6, ls=":"); ax.axvline(emin, color=lm.GRAY, lw=0.6, ls=":")
        ax.text(1.0e4, smin * 0.93, "$S_{\\min}\\approx%d$" % round(smin), color=lm.GRAY, fontsize=7.2, va="top", ha="right")
        ax.text(emin * 0.94, 28, "$E_{\\min}\\approx%d$" % round(emin, -1), color=lm.GRAY, fontsize=7.2, rotation=90,
                ha="right", va="bottom")
        for b_, s_, e_, el in zip(Bs, S, E, Elo):
            ax.plot([el, e_], [s_, s_], color=A, lw=2.2, alpha=0.35, solid_capstyle="butt")
        ax.plot(E, S, "o", color=A, ms=4.2, zorder=3)
        for b_, s_, e_ in zip(Bs, S, E):
            ax.text(e_ * 1.07, s_ * 1.04, f"$B$={b_}", fontsize=7, color=lm.INK, va="bottom")
        ax.plot(2 * emin, 2 * smin, "D", color=lm.INK, ms=4.5, mfc="white", zorder=4)
        lm.annotate(ax, "$B_{\\mathrm{crit}}\\approx%d$" % round(bc), (2 * emin * 1.03, 2 * smin * 0.97),
                    (3.2e3, 120), color=lm.INK)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(7e2, 1.2e4); ax.set_ylim(25, 340)
        from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
        ax.yaxis.set_major_locator(FixedLocator([30, 50, 100, 200, 300])); ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_locator(FixedLocator([1000, 2000, 5000, 10000])); ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("sequences processed $E$"); ax.set_ylabel("optimizer steps $S$")
        ax.set_title("(b) cost of reaching training loss 2.6", loc="left")
        out = dict(B=Bs.tolist(), S=S.tolist(), E=E.tolist(), smin=smin, emin=emin, bcrit=bc)
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_batch_org")
    return dict(noise=nz and [list(zip(r["step"], np.round(r["Bsimple"], 1), np.round(r["train"], 3))) for r in nz],
                batch=out)


# ---------------------------------------------------------------------------
def scale_run(d):
    for suf in ("XL", "L", ""):
        r = load(f"scale_d{d}{suf}")
        if r:
            return r
    return None


def fig_scaling():
    cols = {16: lm.BLUE, 32: lm.PURPLE, 64: A, 128: lm.CORAL}
    fig, axs = lm.figure("wide", aspect=0.42, ncols=2)
    ax = axs[0]
    out = {}
    for d in (16, 32, 64, 128):
        r = scale_run(d)
        if not r:
            continue
        N = r["n_params"]
        H = np.array(r["horizon"]); C = 6 * N * H * 32 * 64
        ax.plot(C, r["val_cool"], "o-", color=cols[d], ms=3.5, lw=1.3, zorder=3)
        lab = f"$d$={d}\n{N/1e3:.0f}k"
        ax.text(C[0] * 0.92, r["val_cool"][0] + 0.02, lab, color=cols[d], fontsize=7.5, ha="right", va="bottom")
        out[d] = dict(N=N, H=r["horizon"], C=C.tolist(), cool=r["val_cool"], const=r["val_const"])
    ax.set_xscale("log")
    ax.set_xlabel("training compute $C\\approx 6ND$ (FLOPs)"); ax.set_ylabel("validation loss after cooldown")
    ax.set_title("(a) loss vs. compute, four widths", loc="left")
    xl = ax.get_xlim(); ax.set_xlim(xl[0] / 2.5, xl[1]); ax.set_ylim(1.7, 2.8)
    r = scale_run(64)
    ax = axs[1]
    if r:
        br, H = np.array(r["branch"]), np.array(r["horizon"])
        ax.plot(br, r["val_const"], "o-", color=lm.GRAY, ms=4, mfc="white", lw=1.2)
        ax.plot(H, r["val_cool"], "o", color=A, ms=4.5)
        for b_, h_, vk, vc in zip(br, H, r["val_const"], r["val_cool"]):
            ax.annotate("", xy=(h_, vc), xytext=(b_, vk),
                        arrowprops=dict(arrowstyle="-|>", color=A, lw=1.0, shrinkA=3, shrinkB=3))
        ax.text(230, 2.56, "constant $\\eta$, no cooldown", color=lm.GRAY, fontsize=7.5)
        ax.text(150, 2.02, "after cooling down for\n25% more steps", color=A, fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([96, 192, 384, 768]); ax.set_xticklabels(["96", "192", "384", "768"])
        ax.set_xlabel("step"); ax.set_ylabel("validation loss")
        ax.set_title("(b) one run, four horizons ($d$=64)", loc="left")
    fig.tight_layout(w_pad=2)
    lm.save(fig, __file__, "ch02_scaling")
    return out


# ---------------------------------------------------------------------------
def fig_horizon():
    sets = [(by_lr(sweep_runs()), A, "600 steps\n(12-step warmup)"),
            (by_lr(load("horizon") or []), lm.BLUE, "150 steps\n(3-step warmup)"),
            (by_lr(load("horizon_w") or []), lm.GREEN, "150 steps\n(12-step warmup)")]
    fig, ax = lm.figure("text", aspect=0.56)
    out = {}
    for g, col, lab in sets:
        if not g:
            continue
        lrs = np.array(list(g)); m = np.array([np.mean([r["final_val"] for r in rs]) for rs in g.values()])
        ib = int(np.argmin(m)); best = m[ib]
        for lr_, rs in g.items():
            for r in rs:
                ax.plot(lr_, r["final_val"] - best, "o", color=col, ms=2.8, alpha=0.45, mec="none")
        ax.plot(lrs, m - best, "-", color=col, lw=1.4)
        ax.plot(lrs[ib], 0, "o", ms=7, mfc="none", mec=col, mew=1.1)
        out[lab] = dict(lrs=lrs.tolist(), means=m.tolist(), best=float(lrs[ib]))
    ax.set_xscale("log"); ax.set_ylim(-0.03, 0.66); ax.set_xlim(3e-4, 1.2e-1)
    ax.set_xlabel("peak learning rate $\\eta$"); ax.set_ylabel("loss above the curve's best point (nats)")
    ax.text(4.2e-4, 0.46, "600 steps", color=A, fontsize=7.5)
    ax.text(2.9e-2, 0.56, "150 steps,\n3-step warmup", color=lm.BLUE, fontsize=7.5, ha="right", va="top")
    if load("horizon_w"):
        ax.text(5.2e-2, 0.2, "150 steps,\n12-step warmup", color=lm.GREEN, fontsize=7.5, ha="left", va="top")
    fig.tight_layout()
    lm.save(fig, __file__, "ch02_horizon")
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["sweep", "sensitivity", "warmup", "schedules", "batch", "scaling", "horizon"]
    for w in which:
        try:
            print(w, json.dumps(globals()[f"fig_{w}"](), default=float))
        except Exception as e:  # missing data while experiments run
            print(w, "skipped:", type(e).__name__, e)
