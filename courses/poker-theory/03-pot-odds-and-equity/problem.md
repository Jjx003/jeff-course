# Pot Odds and Equity

You now know how to count outs and estimate equity. But knowing you have 35% equity on a flush draw means nothing in isolation — it only matters *relative to the price you're being offered*. That price is your **pot odds**, and comparing equity to pot odds is the fundamental calling decision in poker.

---

## What Are Pot Odds?

**Pot odds** express how much of the final pot you have to contribute in order to see the next card (or showdown). The standard formula computes them as a percentage:

$$\text{Pot Odds} = \frac{\text{call amount}}{\text{pot after calling}} \times 100\%$$

where "pot after calling" = current pot + opponent's bet + your call.

### Worked Example

The pot is $\text{\textdollar}100$. Your opponent bets $\text{\textdollar}50$. To continue, you must call $\text{\textdollar}50$. The pot after calling will be $\text{\textdollar}100 + \text{\textdollar}50 + \text{\textdollar}50 = \text{\textdollar}200$.

$$\text{Pot Odds} = \frac{50}{200} = 25\%$$

You're putting in 25% of the final pot. That means you need to win at least 25% of the time for the call to be break-even.

**Pitfall:** The denominator is the pot *after* your call, so it contains the opponent's bet as well as yours. Dividing the call by the pot before the bet (50/100 = 50%) or by the pot plus only your call (50/150 = 33%) both overstate the price. Write out all three pieces — pot, bet, call — every time until it's automatic.

---

## Break-Even Equity

**Break-even equity** is the minimum equity needed for a call to be exactly $\text{\textdollar}0$ EV (neither winning nor losing in the long run). It equals your pot odds expressed as a percentage:

$$\text{Break-Even Equity} = \text{Pot Odds \%}$$

This is not a coincidence, and the reason takes three lines. Open the derivation if you want to see it.

> **Derivation (pot odds → required equity):** Let $q$ be your equity, $P$ the pot before the bet, $B$ the bet, and $C$ your call (here $C = B$). If you call, you win the pot plus the bet with probability $q$ and lose your call with probability $1-q$:
>
> $$\text{EV(call)} = q\,(P + B) - (1 - q)\,C = q\,(P + B + C) - C.$$
>
> The call breaks even when this is zero, so $q^* = C / (P + B + C)$ — your call divided by the final pot, which is exactly the pot-odds percentage. With the bet written as a fraction $b$ of the pot ($B = C = bP$), $q^* = b/(1 + 2b)$, which is the curve plotted below. `theory.md` repeats the argument in more detail.

| Scenario | Pot | Bet | Call | Total pot | Pot Odds | Break-Even Equity |
|---|---|---|---|---|---|---|
| Small bet | \text{\textdollar}100 | \text{\textdollar}25 | \text{\textdollar}25 | \text{\textdollar}150 | 16.7% | 16.7% |
| Half-pot bet | \text{\textdollar}100 | \text{\textdollar}50 | \text{\textdollar}50 | \text{\textdollar}200 | 25% | 25% |
| Pot-sized bet | \text{\textdollar}100 | \text{\textdollar}100 | \text{\textdollar}100 | \text{\textdollar}300 | 33.3% | 33.3% |
| Overbet (2×) | \text{\textdollar}100 | \text{\textdollar}200 | \text{\textdollar}200 | \text{\textdollar}500 | 40% | 40% |

The bigger the bet relative to the pot, the worse the pot odds, and the more equity you need to call profitably — but not proportionally. The required equity $b/(1+2b)$ climbs steeply for small bets and then flattens toward 50%, which no bet can reach:

![Curve of required equity against bet size as a percentage of the pot. It rises from 0 through 16.7% at a quarter-pot bet, 25% at half pot, 30% at three-quarters pot and 33.3% at pot, then flattens to 37.5% at 150% and 40% at 200%, approaching a dashed 50% limit. Each marked size is labelled with the fewest outs whose exact two-card hit rate clears it: 5, 7, 8, 9, 10 and 11 outs.](/courses/poker-theory/required-equity-vs-bet.svg)

---

## Equity: From Outs to a Percentage

From Module 01, you can estimate equity with the Rule of 2 and 4. You now connect that estimate to the calling decision:

$$\text{Call if: Equity} \geq \text{Pot Odds \%}$$

**Key idea:** This is **the calling equation** — call when your equity is at least the share of the final pot you're paying for. It's the single most important formula in poker mathematics, and every later module (bluffing, MDF, ICM) is the same comparison seen from another seat.

### Full Worked Example

**Situation:** You hold 9♥8♥ on a flop of 7♦6♣2♠. The pot is $\text{\textdollar}80$. Your opponent bets $\text{\textdollar}40$.

**Step 1 — Count outs.** You have an open-ended straight draw. Any 5 or any T completes your straight: 4 fives + 4 tens = **8 outs**.

**Step 2 — Estimate equity.** Two cards to come, so Rule of 4: $8 \times 4 = 32\%$.

**Step 3 — Calculate pot odds.** Total pot after calling: $80 + 40 + 40 = \text{\textdollar}160$. Your call is $\text{\textdollar}40$.

$$\text{Pot Odds} = \frac{40}{160} = 25\%$$

**Step 4 — Compare.** Equity (32%) > Pot Odds (25%). **Call.**

If your equity were only 20% — say you were on a gut-shot (4 outs, ~16% by Rule of 4) — the call would be unprofitable at those pot odds.

---

## Equity as a Percentage of the Pot

Another way to frame the same comparison is in dollar terms:

$$\text{EV(call)} = \text{Equity} \times \text{Total Pot} - \text{Call Amount}$$

In the example: $0.32 \times 160 - 40 = 51.20 - 40 = +\text{\textdollar}11.20$ EV per call.

For a gut-shot (16%): $0.16 \times 160 - 40 = 25.60 - 40 = -\text{\textdollar}14.40$ EV. Fold.

---

## Implied Odds: Adjusting for Future Streets

Pot odds are a static snapshot. **Implied odds** account for the additional chips you can win (or lose) on future streets if you hit your draw.

> **Implied odds** = pot odds adjusted upward by the amount you expect to win on later streets if you complete your draw.

If the pot is $\text{\textdollar}100$, your opponent bets $\text{\textdollar}50$ (pot odds = 50/200 = 25%), but you believe you'll win an additional $\text{\textdollar}200$ when you hit your flush, your implied total pot is the $\text{\textdollar}200$ final pot plus that $\text{\textdollar}200$, or $\text{\textdollar}400$:

$$\text{Implied Pot Odds} = \frac{50}{400} = 12.5\%$$

Now a 9-out flush draw (35% equity) is a very profitable call even against a bet that appeared marginal on pure pot odds.

Implied odds are **estimated**, not guaranteed. They require:
1. A hidden, disguised draw (opponent can't see it coming)
2. An opponent who will pay off when you hit
3. A strong enough made hand that your opponent can't fold by the river

**Pitfall:** **Reverse implied odds** work the other way: some hands are technically profitable to call on pot odds but will consistently lose large pots when they hit second-best (e.g. a smaller flush vs. the nut flush). The money you lose after "hitting" comes off the implied-odds side of the ledger.

---

## Common Pot-Odds Reference

Four sizes cover most of the bets you'll face. The outs column assumes two cards to come and a call that takes you to showdown; with only one card to come, divide the equity by about 2.2% per out instead.

| Bet size (% of pot) | Pot odds = needed equity | Fewest flop outs that clear it (exact) |
|---|---|---|
| 25% | 16.7% | 5 (20.4%; 4 outs is 16.5%) |
| 50% | 25% | 7 (27.8%; 6 outs is 24.1%) |
| 100% | 33.3% | 9 (35.0%) |
| 200% | 40% | 11 (41.7%; 10 outs is 38.4%) |

---

## Putting It Together: A Decision Framework

When facing a bet, run through these four steps:

1. **Count outs** — how many cards improve your hand to likely best?
2. **Estimate equity** — Rule of 4 (two cards to come) or Rule of 2 (one card).
3. **Calculate pot odds** — call ÷ (pot + bet + call) × 100%.
4. **Compare** — if equity ≥ pot odds, call. If equity < pot odds, fold (unless implied odds justify it).

This framework converts a feel-based decision into a mathematical one. It won't be perfectly precise every time, but it will be correct far more often than gut feeling.

---

## Recap

- **Pot odds** = your call ÷ total pot after calling, expressed as a percentage.
- **Break-even equity** equals your pot odds — the two numbers are always linked by the EV equation.
- **The calling equation:** call if equity ≥ pot odds. Fold otherwise.
- **Implied odds** adjust pot odds upward when you expect to extract additional value by hitting your draw.
- Larger bets offer worse pot odds and demand more equity to continue profitably.

Next up: [Module 04 — Pot Odds Quiz](../04-pot-odds-quiz/) to sharpen your pot-odds arithmetic on randomised numbers, then [Module 05 — Expected Value](../05-expected-value/) generalises the calling equation into a complete EV framework covering bluffs, value bets, and multi-decision spots.
