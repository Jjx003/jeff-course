#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Supply Chain Systems course.

Run with:

    uv run tools/course-figures/supply_chain_figures.py

Figures are written as SVG into `static/courses/supply-chain-systems/`. The
eight conceptual diagrams already in that directory (system map, forecast
funnel, network capacity map, ...) are hand-drawn and listed in the course's
FIGURES.md; this script does not touch them.

Every number plotted below is computed here, from the closed form the
corresponding module states in prose (newsvendor cost, safety stock, EOQ,
correlated failure), from the worked example's stated inputs, or from a
simulation with a fixed seed (forecast errors, (s,Q) sawtooth, bullwhip).
The freight emission factors are the only external data; their source is in
the caption and in module 11. Run with `--check` to print the numbers the
module text quotes.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "supply-chain-systems"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"
SLATE = "#64748b"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    caption = caption.replace("$", r"\$")
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# Standard normal helpers (no scipy dependency)
# --------------------------------------------------------------------------

def phi(z):
    return np.exp(-0.5 * np.asarray(z, dtype=float) ** 2) / math.sqrt(2 * math.pi)


def Phi(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def z_of(p: float) -> float:
    """Inverse standard normal CDF by bisection (plenty for figures)."""
    lo, hi = -8.0, 8.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def loss(z):
    """Standard normal loss function L(z) = E[(Z - z)^+]."""
    return phi(z) - np.asarray(z) * (1 - Phi(z))


# --------------------------------------------------------------------------
# Module 01: unit price versus landed cost
# --------------------------------------------------------------------------

LANDED = dict(
    weekly_demand=1000, sigma_week=200, z=1.645, holding_rate=0.25, weeks=52,
    near=dict(price=10.00, lead=2, freight=0.15),
    far=dict(price=9.20, lead=8, freight=0.45),
)


def landed_cost(opt):
    p = LANDED
    d, s, z = p["weekly_demand"], p["sigma_week"], p["z"]
    pipeline = d * opt["lead"]
    safety = z * s * math.sqrt(opt["lead"])
    annual_units = d * p["weeks"]
    hold_pipe = pipeline * opt["price"] * p["holding_rate"] / annual_units
    hold_ss = safety * opt["price"] * p["holding_rate"] / annual_units
    return dict(price=opt["price"], freight=opt["freight"], pipe=hold_pipe, ss=hold_ss,
                pipeline=pipeline, safety=safety,
                total=opt["price"] + opt["freight"] + hold_pipe + hold_ss)


def fig_landed_cost() -> None:
    near, far = landed_cost(LANDED["near"]), landed_cost(LANDED["far"])
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    names = ["Near supplier\n2-week lead time", "Far supplier\n8-week lead time"]
    parts = [("price", "unit price", SLATE), ("freight", "freight", BLUE),
             ("pipe", "holding: pipeline stock", AMBER), ("ss", "holding: safety stock", RED)]
    base = 9.0
    for i, c in enumerate([near, far]):
        bottom = base
        for key, label, col in parts:
            h = c[key] if key != "price" else c[key] - base
            ax.bar(i, h, bottom=bottom, color=col, width=0.5,
                   label=label if i == 0 else None, edgecolor="white", linewidth=0.8)
            bottom += h
        ax.text(i, bottom + 0.03, f"${c['total']:.2f} per unit", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
        ax.text(i + 0.29, base + (c["price"] - base) / 2, f"${c['price']:.2f}", va="center",
                fontsize=10, color=MUTED)
    ax.set_xticks([0, 1], names)
    ax.set_xlim(-0.6, 2.25)
    ax.set_ylim(base, 10.6)
    ax.set_ylabel("cost per unit sold (USD)")
    ax.set_title("An 8% lower price becomes a 2% lower landed cost")
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.grid(axis="x", visible=False)
    _finish(fig, "01-landed-cost.svg",
            "Module 01's worked example: 1,000 units/week, weekly demand s.d. 200, 95% cycle service (z = 1.645), holding 25%/year of unit\n"
            "value, buyer owns stock in transit. Pipeline stock = demand x lead time; safety stock = z x 200 x sqrt(lead time). The y-axis starts at $9.")


# --------------------------------------------------------------------------
# Module 02: forecast error metrics
# --------------------------------------------------------------------------

def forecast_series():
    rng = np.random.default_rng(150)
    weeks = 52
    actual = np.round(rng.normal(100, 15, weeks))
    unbiased = np.full(weeks, 100.0)
    biased = np.full(weeks, 106.0)
    return actual, unbiased, biased


def fig_forecast_error() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.5))
    # (a) MAPE term for a fixed absolute miss of 8 units
    A = np.linspace(1, 120, 400)
    a1.plot(A, 100 * 8 / A, color=RED, lw=2)
    for x in (2, 10, 100):
        a1.plot([x], [800 / x], "o", color=INK, ms=5)
        a1.annotate(f"A = {x}: {800 / x:.0f}%", (x, 800 / x), xytext=(12, 6),
                    textcoords="offset points", fontsize=10)
    a1.set_yscale("log")
    a1.set_xlabel("actual demand that week, A")
    a1.set_ylabel("that week's |e| / A  (%)")
    a1.set_title("(a) The same 8-unit miss, as a percentage")
    a1.set_ylim(4, 1200)
    # (b) cumulative error: unbiased vs 6% high
    actual, unb, bia = forecast_series()
    t = np.arange(1, len(actual) + 1)
    a2.plot(t, np.cumsum(actual - unb), color=BLUE, lw=2, label="unbiased (always 100)")
    a2.plot(t, np.cumsum(actual - bia), color=ORANGE, lw=2, label="biased (always 106)")
    a2.axhline(0, color=MUTED, lw=1)
    a2.set_xlabel("week")
    a2.set_ylabel("cumulative error  sum(A - F)")
    a2.set_title("(b) Bias shows up as drift, not as noise")
    a2.legend(frameon=False, fontsize=10, loc="lower left")
    _finish(fig, "02-forecast-error.svg",
            "(a) MAPE divides each miss by that week's actual, so one low-volume week can dominate the average. (b) 52 weeks of demand drawn\n"
            "from Normal(100, 15) with a fixed seed. Both forecasts have MAE 12.75 units; only the cumulative sum exposes the 6-unit bias.")


# --------------------------------------------------------------------------
# Module 03: newsvendor and safety stock
# --------------------------------------------------------------------------

NV = dict(mu=1000.0, sigma=200.0, cu=30.0, co=10.0)


def nv_cost(Q):
    mu, s, cu, co = NV["mu"], NV["sigma"], NV["cu"], NV["co"]
    z = (np.asarray(Q) - mu) / s
    return s * (co * z + (co + cu) * loss(z))


def fig_newsvendor_cost() -> None:
    mu, s, cu, co = NV["mu"], NV["sigma"], NV["cu"], NV["co"]
    cr = cu / (cu + co)
    zstar = z_of(cr)
    qstar = mu + zstar * s
    Q = np.linspace(500, 1700, 500)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    z = (Q - mu) / s
    over = s * co * (z + loss(z))
    under = s * cu * loss(z)
    ax.plot(Q, over, color=BLUE, lw=1.6, ls="--", label="expected overage cost  Co E[(Q-D)+]")
    ax.plot(Q, under, color=RED, lw=1.6, ls="--", label="expected underage cost  Cu E[(D-Q)+]")
    ax.plot(Q, nv_cost(Q), color=INK, lw=2.4, label="expected total cost")
    for q, lab, col, dx in [(mu, f"order the mean: ${float(nv_cost(mu)):,.0f}", MUTED, -12),
                            (qstar, f"Q* = {qstar:,.0f}: ${float(nv_cost(qstar)):,.0f}", GREEN, 12)]:
        ax.plot([q], [nv_cost(q)], "o", color=col, ms=7, zorder=5)
        ax.annotate(lab, (q, float(nv_cost(q))), xytext=(dx, -26), textcoords="offset points",
                    ha="right" if dx < 0 else "left", fontsize=10, color=col)
    ax.set_xlabel("order quantity Q (units)")
    ax.set_ylabel("expected cost (USD)")
    ax.set_ylim(0, 9000)
    ax.set_title("Newsvendor: the cost curve bottoms out at the 75th percentile")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center")
    _finish(fig, "03-newsvendor-cost.svg",
            "Demand ~ Normal(1,000, 200), Cu = $30, Co = $10, so the critical ratio is 0.75 and Q* = 1,000 + 0.674 x 200.\n"
            "Expected cost G(Q) = sigma [Co z + (Co + Cu) L(z)] with z = (Q - mu)/sigma and L the standard normal loss function.")


def fig_safety_service() -> None:
    p = np.linspace(0.5, 0.9995, 600)
    zs = np.array([z_of(x) for x in p])
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(100 * p, zs, color=VIOLET, lw=2.4)
    for csl in (0.75, 0.90, 0.95, 0.99, 0.999):
        zz = z_of(csl)
        ax.plot([100 * csl], [zz], "o", color=INK, ms=5)
        ax.annotate(f"{100 * csl:g}%: z = {zz:.2f}", (100 * csl, zz), xytext=(-10, 8),
                    textcoords="offset points", ha="right", fontsize=10)
    ax.set_xlabel("cycle service level target (%)")
    ax.set_ylabel("safety factor z  (safety stock / sigma_LTD)")
    ax.set_xlim(50, 100.5)
    ax.set_ylim(0, 3.5)
    ax.set_title("Each extra nine of service costs more safety stock than the last")
    _finish(fig, "03-safety-stock-service.svg",
            "z is the standard normal quantile of the target, so safety stock = z x sigma_LTD. Going from 90% to 95% adds 0.36 sigma;\n"
            "95% to 99% adds 0.68 sigma; 99% to 99.9% adds 0.76 sigma. The curve is the inverse normal CDF, nothing else.")


# --------------------------------------------------------------------------
# Module 05: (s, Q) sawtooth
# --------------------------------------------------------------------------

SQ = dict(mean=20, sd=6, lead=5, Q=200, days=70, seed=11)


def sq_reorder_point():
    return round(SQ["mean"] * SQ["lead"] + 1.645 * SQ["sd"] * math.sqrt(SQ["lead"]))


def simulate_sq():
    rng = np.random.default_rng(SQ["seed"])
    s, Q, L = sq_reorder_point(), SQ["Q"], SQ["lead"]
    on_hand = 160
    pipeline = []  # (arrival_day, qty)
    oh, ip, orders, arrivals = [], [], [], []
    for day in range(SQ["days"]):
        got = sum(q for a, q in pipeline if a == day)
        if got:
            arrivals.append(day)
        pipeline = [(a, q) for a, q in pipeline if a != day]
        on_hand += got
        d = max(0, round(rng.normal(SQ["mean"], SQ["sd"])))
        on_hand -= d
        position = on_hand + sum(q for _, q in pipeline)
        while position <= s:
            pipeline.append((day + L, Q))
            orders.append(day)
            position += Q
        oh.append(on_hand)
        ip.append(position)
    return np.array(oh), np.array(ip), orders, arrivals, s


def fig_sawtooth() -> None:
    oh, ip, orders, arrivals, s = simulate_sq()
    t = np.arange(len(oh))
    fig, ax = plt.subplots(figsize=(10.0, 4.7))
    ax.step(t, ip, where="post", color=BLUE, lw=1.8, label="inventory position (on-hand + on-order - backlog)")
    ax.step(t, oh, where="post", color=INK, lw=2.2, label="net on-hand (negative = backlog)")
    ax.axhline(s, color=RED, lw=1.4, ls="--")
    ax.text(len(t) + 8.5, s + 6, f"reorder\npoint s = {s}", color=RED, ha="right", fontsize=10)
    ax.set_xlim(-1, len(t) + 9)
    ax.axhline(0, color=MUTED, lw=1)
    for k, d in enumerate(orders):
        ax.axvline(d, color=AMBER, lw=1, alpha=0.6, label="order placed (Q = 200)" if k == 0 else None)
    ax.set_xlabel("day")
    ax.set_ylabel("units")
    ax.set_ylim(min(-40, oh.min() - 10), 420)
    ax.set_title("(s, Q): trigger on inventory position, not on what is on the shelf")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    _finish(fig, "05-inventory-sawtooth.svg",
            f"Daily demand ~ Normal(20, 6) rounded, fixed seed; lead time 5 days; s = 20 x 5 + 1.645 x 6 x sqrt(5) = {s}; Q = 200.\n"
            "Each order lifts the position line at once; the on-hand line only jumps 5 days later, when the truck arrives.")


# --------------------------------------------------------------------------
# Module 06: correlated failure of two suppliers
# --------------------------------------------------------------------------

def fig_correlated_backup() -> None:
    p = 0.10
    rho = np.linspace(0, 1, 200)
    both = p * p + rho * p * (1 - p)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(rho, 100 * both, color=RED, lw=2.4)
    ax.axhline(100 * p, color=MUTED, lw=1.2, ls="--")
    ax.text(0.02, 100 * p + 0.25, "single supplier: 10%", color=MUTED, fontsize=10)
    for r, lab in [(0.0, "independent regions"), (0.5, "shared port or grid"), (0.9, "same industrial park")]:
        v = 100 * (p * p + r * p * (1 - p))
        ax.plot([r], [v], "o", color=INK, ms=6)
        ax.annotate(f"{lab}\nrho = {r:g}: {v:.1f}%", (r, v), xytext=(8, 55) if r == 0 else (10, -30), textcoords="offset points", va="bottom" if r == 0 else "baseline",
                    fontsize=10)
    ax.set_xlabel("correlation of the two suppliers' outages, rho")
    ax.set_ylabel("P(both down in a year)  (%)")
    ax.set_ylim(0, 11.5)
    ax.set_xlim(-0.02, 1.08)
    ax.set_title("A second supplier only helps as much as its failures are independent")
    _finish(fig, "06-correlated-backup.svg",
            "Each supplier is down in a given year with probability p = 0.10. For two Bernoulli outages with correlation rho,\n"
            "P(both) = p^2 + rho p (1 - p): 1% if independent, rising linearly to 10% (no protection at all) if perfectly correlated.")


# --------------------------------------------------------------------------
# Module 07: bullwhip in a four-stage chain
# --------------------------------------------------------------------------

BW = dict(mean=100.0, sd=10.0, p=5, L=2, stages=4, seed=3)


def bullwhip_orders(n: int, seed: int):
    rng = np.random.default_rng(seed)
    p, L = BW["p"], BW["L"]
    series = [rng.normal(BW["mean"], BW["sd"], n)]
    for _ in range(BW["stages"]):
        d = series[-1]
        q = np.full(n, np.nan)
        # q_t = d_{t-1} + (L/p)(d_{t-1} - d_{t-1-p})
        q[p + 1:] = d[p:-1] + (L / p) * (d[p:-1] - d[:-p - 1])
        q[: p + 1] = BW["mean"]
        series.append(q)
    return series


def bullwhip_ratios():
    series = bullwhip_orders(400_000, 99)
    burn = 200
    v0 = np.var(series[0][burn:])
    return [float(np.var(s[burn:]) / v0) for s in series[1:]]


def fig_bullwhip() -> None:
    series = bullwhip_orders(130, BW["seed"])
    ratios = bullwhip_ratios()
    t = np.arange(50, 130)
    names = ["customer demand", "retailer orders", "wholesaler orders", "distributor orders", "factory orders"]
    cols = [INK, BLUE, TEAL, AMBER, RED]
    fig, axes = plt.subplots(5, 1, figsize=(10.0, 7.8), sharex=True, sharey=True)
    for k, (ax, sname, col) in enumerate(zip(axes, names, cols)):
        ax.axhline(BW["mean"], color=MUTED, lw=0.8)
        ax.fill_between(t - 50, BW["mean"], series[k][t], color=col, alpha=0.18, lw=0)
        ax.plot(t - 50, series[k][t], color=col, lw=1.6)
        lab = sname if k == 0 else f"{sname}: variance x {ratios[k - 1]:.1f}"
        ax.text(0.005, 0.95, lab, transform=ax.transAxes, va="top", fontsize=10, color=col,
                fontweight="bold")
        ax.set_ylim(-80, 300)
        ax.set_yticks([0, 100, 200])
    axes[-1].set_xlabel("week")
    axes[2].set_ylabel("units per week")
    axes[0].set_title("Same customers, same ordering rule at every stage: the swings grow upstream")
    _finish(fig, "07-bullwhip-simulation.svg",
            "Demand iid Normal(100, 10), fixed seed. Each stage forecasts with a 5-period moving average of the orders it receives and orders\n"
            "q_t = d_(t-1) + (L/p)(d_(t-1) - d_(t-1-p)), L = 2, p = 5; negative orders (returns) are allowed so the rule stays linear.\n"
            "Variance ratios measured over 400,000 periods; the retailer's matches 1 + 2L/p + 2L^2/p^2 = 2.12.")


# --------------------------------------------------------------------------
# Module 08: TL versus LTL
# --------------------------------------------------------------------------

TL = dict(flat=2000.0, capacity=40000, ltl_min=150.0,
          breaks=[(0, 30.0), (5000, 24.0), (10000, 18.0), (20000, 14.0)])


def ltl_cost(w: float) -> float:
    """LTL charge with weight breaks and deficit weighting (rate as next break if cheaper)."""
    best = math.inf
    for i, (lo, rate) in enumerate(TL["breaks"]):
        hi = TL["breaks"][i + 1][0] if i + 1 < len(TL["breaks"]) else math.inf
        if w < hi:
            billed = max(w, lo)
            best = min(best, rate * billed / 100)
    return max(TL["ltl_min"], best)


def tl_breakeven() -> float:
    lo, hi = 1.0, TL["capacity"]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ltl_cost(mid) < TL["flat"]:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fig_tl_ltl() -> None:
    w = np.linspace(100, TL["capacity"], 1200)
    c = np.array([ltl_cost(x) for x in w])
    be = tl_breakeven()
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    ax.plot(w / 1000, c, color=BLUE, lw=2.2, label="LTL (weight breaks, deficit weighting)")
    ax.plot(w / 1000, np.full_like(w, TL["flat"]), color=ORANGE, lw=2.2, label="full truckload (flat)")
    ax.axvspan(be / 1000, TL["capacity"] / 1000, color=ORANGE, alpha=0.08)
    ax.axvline(be / 1000, color=MUTED, lw=1, ls="--")
    ax.text(be / 1000 + 0.4, 4400, f"TL is cheaper above\n~{be:,.0f} lb", fontsize=10, color=INK)
    ax.set_xlabel("shipment weight (thousand lb)")
    ax.set_ylabel("cost of the shipment (USD)")
    ax.set_ylim(0, 6000)
    ax.set_xlim(0, 40)
    ax.set_title("One 800-mile lane, two pricing logics")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    _finish(fig, "08-tl-vs-ltl.svg",
            "Illustrative tariff, not a quote: TL $2,000 flat for the lane; LTL $30/$24/$18/$14 per hundredweight at 0/5k/10k/20k lb, $150 minimum.\n"
            "The flat stretches below 5k, 10k and 20k lb are deficit weighting: a shipment is billed at the next break when that is cheaper.")


# --------------------------------------------------------------------------
# Module 09: EOQ
# --------------------------------------------------------------------------

EOQ = dict(D=12000.0, S=150.0, h=2.0)


def fig_eoq() -> None:
    D, S, h = EOQ["D"], EOQ["S"], EOQ["h"]
    qs = math.sqrt(2 * D * S / h)
    Q = np.linspace(200, 4000, 600)
    order = D * S / Q
    hold = h * Q / 2
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    ax.plot(Q, order, color=BLUE, lw=1.6, ls="--", label="ordering/setup cost  DS/Q")
    ax.plot(Q, hold, color=AMBER, lw=1.6, ls="--", label="holding cost  hQ/2")
    ax.plot(Q, order + hold, color=INK, lw=2.4, label="total")
    tc = math.sqrt(2 * D * S * h)
    ax.plot([qs], [tc], "o", color=GREEN, ms=7)
    ax.annotate(f"Q* = {qs:,.0f}, cost ${tc:,.0f}/yr", (qs, tc), xytext=(1720, 330),
                textcoords="data", color=GREEN, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=1))
    for q in (1000, 2 * qs):
        v = D * S / q + h * q / 2
        ax.plot([q], [v], "o", color=MUTED, ms=5)
        ax.annotate(f"Q = {q:,.0f}: +{100 * (v / tc - 1):.0f}%", (q, v), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=10, color=MUTED)
    ax.set_xlabel("batch size Q (units)")
    ax.set_ylabel("annual cost (USD)")
    ax.set_ylim(0, 8000)
    ax.set_title("EOQ: a flat-bottomed bowl where the two costs cross")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    _finish(fig, "09-eoq-cost.svg",
            "D = 12,000 units/yr, S = $150 per setup, h = $2 per unit-year. Q* = sqrt(2DS/h) = 1,342 and the minimum cost is sqrt(2DSh) = $2,683.\n"
            "Doubling the batch costs only 25% more: TC(Q)/TC* = (Q/Q* + Q*/Q)/2. That flatness is why EOQ survives rough inputs.")


# --------------------------------------------------------------------------
# Module 10: TTR versus TTS
# --------------------------------------------------------------------------

TTR_TTS = [("port closure", 21, 28), ("supplier quality escape", 35, 12), ("regional power outage", 50, 18)]


def fig_ttr_tts() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y = np.arange(len(TTR_TTS))[::-1]
    for yi, (name, ttr, tts) in zip(y, TTR_TTS):
        ax.barh(yi + 0.18, ttr, height=0.34, color=RED, label="time to recover (TTR)" if yi == y[0] else None)
        ax.barh(yi - 0.18, tts, height=0.34, color=GREEN, label="time to survive (TTS)" if yi == y[0] else None)
        gap = ttr - tts
        msg = f"gap {gap} days of customer impact" if gap > 0 else f"covered, {-gap} days to spare"
        ax.text(max(ttr, tts) + 1.5, yi, msg, va="center", fontsize=10, color=RED if gap > 0 else GREEN)
    ax.set_yticks(y, [n for n, _, _ in TTR_TTS])
    ax.set_xlabel("days after the disruption starts")
    ax.set_xlim(0, 88)
    ax.grid(axis="y", visible=False)
    ax.set_title("Customer impact begins when TTS runs out before TTR does")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    _finish(fig, "10-ttr-vs-tts.svg",
            "TTR values are the lab's recovery_days. TTS values are illustrative: days the network can keep serving demand from inventory\n"
            "and alternates. The exposed gap is max(0, TTR - TTS); mitigations either raise TTS (buffers, qualified alternates) or cut TTR.")


# --------------------------------------------------------------------------
# Module 11: freight emission intensity by mode
# --------------------------------------------------------------------------

# kg CO2e per tonne-km. Ocean and air: UK DESNZ 2025 conversion factors; truck and
# rail: New Zealand Measuring Emissions guide 2026 (Ministry for the Environment),
# both as tabulated in that guide's freight section.
MODES = [
    ("bulk carrier (avg)", 0.00353, TEAL),
    ("container ship (avg)", 0.01612, TEAL),
    ("freight rail (NZ)", 0.0272, BLUE),
    ("long-haul heavy truck (NZ)", 0.105, AMBER),
    ("long-haul air freight", 0.5313, RED),
    ("long-haul air, with RF", 0.89939, RED),
]


def fig_emission_modes() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y = np.arange(len(MODES))[::-1]
    for yi, (name, f, col) in zip(y, MODES):
        ax.barh(yi, f * 1000, color=col, height=0.6, alpha=0.9 if "RF" not in name else 0.5)
        ax.text(f * 1000 * 1.12, yi, f"{f * 1000:,.1f}", va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_yticks(y, [m[0] for m in MODES])
    ax.set_xlim(1, 3000)
    ax.set_xlabel("kg CO2e to move 1 tonne 1,000 km  (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Mode choice moves freight emissions by two orders of magnitude")
    _finish(fig, "11-freight-emission-factors.svg",
            "Ocean and air: UK DESNZ 2025 GHG conversion factors (air without and with the radiative-forcing uplift). Truck and rail: New Zealand\n"
            "Ministry for the Environment, Measuring Emissions guide 2026. Both as tabulated in that guide; national fleets differ, so use local factors.")


# --------------------------------------------------------------------------


def check() -> None:
    near, far = landed_cost(LANDED["near"]), landed_cost(LANDED["far"])
    for k, c in (("near", near), ("far", far)):
        print(k, {x: round(v, 4) for x, v in c.items()})
    actual, unb, bia = forecast_series()
    for name, f in (("unbiased", unb), ("biased", bia)):
        e = actual - f
        print(name, "ME", e.mean().round(2), "MAE", np.abs(e).mean().round(2), "cum", e.sum())
    mu, s = NV["mu"], NV["sigma"]
    zs = z_of(0.75)
    print("nv z*", round(zs, 4), "Q*", round(mu + zs * s, 1), "G(Q*)", round(float(nv_cost(mu + zs * s)), 1),
          "G(mu)", round(float(nv_cost(mu)), 1), "L(z*)", round(float(loss(zs)), 4),
          "short", round(float(s * loss(zs)), 1))
    for p in (0.75, 0.9, 0.95, 0.98, 0.99, 0.999):
        print("z", p, round(z_of(p), 4))
    print("sq s", sq_reorder_point())
    print("bullwhip ratios", [round(r, 3) for r in bullwhip_ratios()])
    print("tl breakeven", round(tl_breakeven(), 1), "ltl 4000", ltl_cost(4000), "ltl 9000", ltl_cost(9000),
          "ltl 12000", ltl_cost(12000))
    D, S, h = EOQ["D"], EOQ["S"], EOQ["h"]
    print("eoq", math.sqrt(2 * D * S / h), math.sqrt(2 * D * S * h), D * S / 1000 + h * 500)


def main() -> None:
    if "--check" in sys.argv:
        check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fig_landed_cost()
    fig_forecast_error()
    fig_newsvendor_cost()
    fig_safety_service()
    fig_sawtooth()
    fig_correlated_backup()
    fig_bullwhip()
    fig_tl_ltl()
    fig_eoq()
    fig_ttr_tts()
    fig_emission_modes()


if __name__ == "__main__":
    main()
