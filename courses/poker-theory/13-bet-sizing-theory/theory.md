# Bet Sizing Theory

## Why Bet Size Matters

Every bet size creates a different trade-off:

| Bet size | Fold equity | When called | Required bluff ratio |
|---|---|---|---|
| Small (25–33% pot) | Low | More calls from weaker hands | Many bluffs relative to value |
| Medium (50–75% pot) | Moderate | Moderate call range | Moderate bluff ratio |
| Large (pot or more) | High | Fewer, stronger calls | Fewer bluffs per value combo |

Neither extreme is inherently better. The right size depends on what your range *is*.

---

## Polarised vs Merged Ranges

### Polarised Range

A **polarised range** is bimodal: it contains strong hands (the nuts or near-nuts) and bluffs, but few medium-strength hands. Examples:

- A river betting range after a checked turn: you held back your medium hands but bet your best and worst
- A river overbet range: only your strongest combos can sustain the bluff-to-value ratio

**Polarised ranges use large bets.** Here is why:

1. Your strong hands extract maximum value against the portion of villain's range that calls
2. Your bluffs maximise fold equity — villain must fold at a low MDF when facing a large bet
3. Your medium hands are not in the range, so you do not pay the cost of betting them and getting called by better

Because MDF drops with bet size, a polarised range *benefits* from the defender having to fold more often. At the equilibrium, the defender calls their best MDF-fraction and folds the rest — exactly the situation where your strong hands extract max and your bluffs win the pot.

### Merged (Linear) Range

A **merged range** contains many medium-strength hands — top pair, strong two-pair, over pairs — without a sharp bimodal distribution. Examples:

- Continuation betting a flop where you have top-pair-top-kicker and many similar holdings
- Betting the turn with a range full of one-pair hands

**Merged ranges use small bets.** Here is why:

1. A small bet gets called by a wide portion of villain's range, including hands you beat
2. A large bet would force villain to fold all the hands you beat and call only with hands that beat you
3. Small bets also need only a few bluffs to stay balanced (alpha is smaller, so fewer bluffs per value combo)

> **Rule of thumb:** Ask yourself "what happens when villain calls with a strong hand?" If you are crushed, you are polarised — use large bets. If you often still have the best hand, you are merged — use small bets.

---

## Geometric Bet Sizing

When you intend to build the pot up to a stack-sized commitment by a specific street, you want each bet to be proportional so that:

- No single bet is so small that it cannot grow the pot enough to reach the commitment point
- No single bet is so large that subsequent streets become trivially small or implausible

**Geometric sizing** solves this by making the pot grow by the same *factor* $g$ on each street.

### Deriving the Geometric Ratio

Let:
- $P_0$ = current pot before betting
- $S$ = effective stacks (amount each player has behind)
- $n$ = number of streets remaining (including this one)

If each bet of size $B_i$ grows the pot from $P_i$ to $P_i + 2B_i = g \cdot P_i$, then:

$$B_i = \frac{g - 1}{2} \cdot P_i$$

After $n$ streets of geometric betting the pot equals $g^n \cdot P_0$, and each player has put in half of the growth, $P_0(g^n - 1)/2$. The target is for that to be the whole stack, so the last bet is all-in:

$$\frac{P_0\,(g^n - 1)}{2} = S \implies g^n = 1 + \frac{2S}{P_0} \implies g = \left(1 + \frac{2S}{P_0}\right)^{1/n}$$

Equivalently, using the **stack-to-pot ratio** (SPR) $= S / P_0$:

$$\boxed{g = \left(1 + 2\,\text{SPR}\right)^{1/n}, \qquad \text{bet each street} = \frac{g-1}{2} \times P_{\text{current}}}$$

A tempting shortcut, $g = \text{SPR}^{1/n}$, solves a different problem: it grows the pot to *one stack* ($g^n P_0 = S$), not the stacks into the pot. At SPR 8 over three streets it gives 50% bets that leave each player \$450 of \$800 behind after the river — no all-in at all.

### Worked Example

**Setup:** Pot = \$100, effective stacks = \$1,300 (SPR = 13), 3 streets remaining (flop, turn, river).

$$g = (1 + 26)^{1/3} = 27^{1/3} = 3$$

| Street | Current pot | Bet = $(g-1)/2 \times P$ | New pot after call | Behind |
|---|---|---|---|---|
| Flop | \$100 | $(3-1)/2 \times 100 = \$100$ (pot) | \$300 | \$1,200 |
| Turn | \$300 | $(3-1)/2 \times 300 = \$300$ (pot) | \$900 | \$900 |
| River | \$900 | $(3-1)/2 \times 900 = \$900$ — all-in | \$2,700 | \$0 |

When $1 + 2\,\text{SPR}$ is a perfect $n$th power the fraction is round. At SPR 8 over three streets $g = 17^{1/3} \approx 2.571$ and every bet is about 78.6% of the pot: \$78.60 into \$100, about \$202 into \$257, then a \$519 shove into \$661.

```mermaid
flowchart LR
    A["Pot $100\nStacks $1,300\nSPR = 13"] -->|"Bet $100\n(pot)"| B["Pot $300\nBehind $1,200"]
    B -->|"Bet $300\n(pot)"| C["Pot $900\nBehind $900"]
    C -->|"Bet $900\n(pot, all-in)"| D["Pot $2,700\nAll-in"]
```

### Common SPR and Street Configurations

| SPR | Streets | $g = (1 + 2\,\text{SPR})^{1/n}$ | Bet as % of pot |
|---|---|---|---|
| 1.5 | 2 | 2.00 | 50% |
| 2 | 2 | 2.24 | 62% |
| 4 | 2 | 3.00 | 100% (pot-sized) |
| 7.5 | 2 | 4.00 | 150% (overbet) |
| 3.5 | 3 | 2.00 | 50% |
| 8 | 3 | 2.57 | 79% |
| 13 | 3 | 3.00 | 100% (pot-sized) |

**Key takeaway:** deep stacks (high SPR) require either many streets or large bet sizes to get all-in geometrically. Shallow stacks (low SPR) permit smaller bets per street.

---

## Overbets

An **overbet** is a bet exceeding 100% of the pot. Overbets are not reckless — they are a specific tool for specific situations.

**When to overbet:**

1. **Nut-heavy river range:** when your range has many more nutted hands than your opponent's, you can bet large and force them to a very low MDF. They must call with a tiny fraction of their range, but you extract enormous value from every call.

2. **Blocking the turn to set up a river overbet:** sometimes you use a small turn bet to deny equity cheaply, then overbet the river when draws missed.

3. **Range advantage:** if the board texture connects better with your range than opponent's (e.g. you have all the flushes, they have none), you can size up to exploit the asymmetry.

**MDF against an overbet:**

$$\text{MDF} = \frac{P}{P + 2P} = \frac{1}{3} \approx 33\%$$

Against a 2× pot overbet, the defender must call only 33% of their range. This sounds generous to the defender — but you must construct your overbet range correctly. The bluff *fraction* of your betting range is $B/(P+2B) = 2P/5P = 40\%$ (a 3:2 value-to-bluff ratio). If you cannot find enough strong bluffs, overbetting backfires. (Note: the defender's max fold frequency here is $\alpha = 2P/3P = 67\%$ — that 67% is a fold frequency, not your bluff share.)

---

## Protection Bets

A **protection bet** is a small bet made not primarily for value or fold equity, but to deny equity to drawing hands at a low price.

**Example:** You hold top pair on a wet board (e.g. $K\heartsuit 8\heartsuit 5\spadesuit$ with $K\clubsuit Q\clubsuit$). Villain's range contains flush draws, straight draws, and combo draws. If you check, they get a free card to improve. A small bet (25–33% pot) makes it unprofitable for their draws to continue — or charges them to do so.

Protection bets are common in:
- Early streets with a merged range (you have top pair, not the nuts)
- Boards where your hand is vulnerable to many turns/rivers
- Out of position, where you cannot control the price villain gets to see cards

**Critical caveat:** protection bets are not pure GTO tools — they are closer to exploitative adjustments against opponents who check back draws aggressively. At pure GTO, pot equity is "protected" through correct betting frequencies, not by charging draws specifically. But in practice, protection bets have positive EV against most opponents.

---

## IP vs OOP Sizing

**In position (IP):** The bettor acts last, so they have more information and more flexibility. IP players can use larger sizes more freely because:
- They see the opponent's action before deciding
- They can bet river after opponent checks without fear of a check-raise
- Their range advantages are easier to leverage

**Out of position (OOP):** The bettor acts first, giving the opponent the option to raise. OOP players generally bet smaller because:
- A large OOP bet followed by a call leaves the OOP player to bet again on the next street under the same positional disadvantage
- Balancing large OOP bets across all board textures is difficult without a solver
- Smaller OOP bets limit the max loss to a check-raise

In practice: if you are OOP, default to 33–50% pot bets unless you have a specific, strong reason to deviate. IP, you can explore larger sizes on boards where you have a significant range advantage.

---

## Choosing the Right Bet Size: Decision Framework

```mermaid
flowchart TD
    A["What is my range?"] --> B{"Polarised?\n(nuts + bluffs)"}
    A --> C{"Merged/linear?\n(medium hands)"}
    B -->|Yes| D["Use large bets\n(75% pot or more)"]
    C -->|Yes| E["Use small bets\n(25–50% pot)"]
    D --> F{"Planning to\nget all-in?"}
    E --> F
    F -->|Yes| G["Calculate geometric\nratio g = (1+2·SPR)^(1/n)\nBet = (g-1)/2 × pot"]
    F -->|No| H["Choose size based\non bluff:value ratio\nand MDF target"]
```

---

## Quick-Reference Formulas

| Concept | Formula |
|---|---|
| Geometric ratio | $g = \left(1 + \dfrac{2S}{P}\right)^{1/n}$ |
| Bet size each street | $B = \dfrac{g - 1}{2} \times P_{\text{current}}$ |
| MDF at overbet (2× pot) | $\dfrac{P}{3P} = 33\%$ |
| Bluff fraction for overbet (2× pot) | $\dfrac{B}{P+2B} = \dfrac{2P}{5P} = 40\%$ |
| Max fold $\alpha$ at overbet (2× pot) | $\dfrac{2P}{3P} = 67\%$ |

---

## Recap

- **Polarised ranges** (strong hands + bluffs) → large bets to maximise fold equity and extract value
- **Merged ranges** (medium hands) → small bets to get called by hands you beat
- **Geometric sizing**: $g = (1 + 2\,\text{SPR})^{1/n}$; bet $(g-1)/2 \times$ current pot on each street to reach all-in evenly across $n$ streets
- **Overbets** exploit nut-heavy range advantages on the river; require many bluffs (a 2× pot overbet needs a bluff fraction of $B/(P+2B) = 40\%$, i.e. a 3:2 value-to-bluff ratio)
- **Protection bets** are small bets that deny equity to draws cheaply; closer to exploitative than pure GTO
- **IP vs OOP**: in position can use larger sizes more freely; out of position should default to smaller bets

**Next:** Module 14 drills these sizing calculations on randomised numbers; Module 15 then applies the principles to specific board textures — how the cards on the board change which sizes and which ranges are appropriate.
