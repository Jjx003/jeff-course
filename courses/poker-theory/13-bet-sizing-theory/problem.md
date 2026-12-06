# Bet Sizing Theory

You now know *how often* to bet and call — MDF tells you that. The next question is: *how much*? Bet sizing is not arbitrary. The optimal size depends on your range composition, your position, and whether you plan to bet on future streets.

This module answers three interconnected questions:

1. **What size fits my range?** Polarised ranges demand different sizes than merged ranges.
2. **How do I build toward an all-in across multiple streets?** Geometric sizing bets the same fraction of the pot on every street, chosen from the stack-to-pot ratio so the last bet is all-in.
3. **When and why do overbets appear in a GTO strategy?** Large bets have uses beyond aggression — they exploit specific range advantages.

By the end you will be able to calculate the geometric bet size for any stack-depth and street count, and explain why each size choice follows from the structure of the betting range.

---

## 1. Why Bet Size Matters

Every bet size creates a different pay-off matrix:

- **Larger bets** generate more fold equity (villain must fold at a low MDF) and extract more value per call — but also risk more and require a higher bluff ratio in your range.
- **Smaller bets** charge less and get called by a wider portion of villain's range — useful when you want hands you beat to call, but weak fold equity against draws you want to fold.

The fundamental insight is that **bet size must match range composition**. A size that is optimal for a polarised range is actively harmful for a merged range, and vice versa. Getting this wrong costs EV in both directions — either you are over-bluffing (exploitable by calls) or under-bluffing (exploitable by folds).

---

## 2. Polarised vs Merged Sizing

### Polarised Range

A **polarised range** is bimodal: it contains strong hands (near-nuts) and pure bluffs, but few medium-strength hands. This structure arises naturally on the river when you have been checking your medium hands and betting your best and worst.

**Polarised ranges use large bets (75%–150% pot).** The reasoning:

1. Your strong hands extract maximum value from every call — the larger the bet, the more you win when you are right.
2. Your bluffs maximise fold equity. A large bet forces villain to a low MDF, which means they must fold a high proportion of their range, making bluffs profitable even when they have some equity.
3. Your medium hands are absent, so you do not pay the cost of betting a medium hand into a range that beats you.

### Merged (Linear) Range

A **merged range** contains many medium-strength hands — top pair, strong two-pair, over-pairs — arranged on a roughly linear value continuum without a sharp bimodal split.

**Merged ranges use small bets (25%–50% pot).** The reasoning:

1. A small bet is called by a wide portion of villain's range, including hands you beat — exactly the hands you want to extract value from.
2. A large bet causes villain to fold the weak hands you beat and call only with strong hands that beat you. You lose value.
3. Small bets also need only a few bluffs to stay balanced ($\alpha$ is small, meaning fewer bluffs per value combo), which suits a range that is mostly medium-strength value.

### Side-by-Side Comparison

| Range type | Bet size | MDF for villain | Why it fits |
|---|---|---|---|
| Polarised (nuts + bluffs) | 75%–150% pot | 40%–57% | Folds medium hands; extracts from strong calls |
| Merged (medium hands) | 25%–50% pot | 67%–80% | Calls from weaker hands provide value |

> **Rule of thumb:** when villain calls with a strong hand, ask whether you still likely have the best hand. If yes, you are merged — bet small. If you are crushed, you are polarised — bet large.

---

## 3. Geometric Bet Sizing

When you intend to get the stacks in by the river, you want every bet to be the *same fraction of the pot*, so that no street's bet is implausibly large or trivially small, and the last bet puts in exactly the last chip. This is **geometric sizing**. It matters because, against a defender who continues at MDF on every street, spreading the money evenly is what maximises how often you win their whole stack.

### The Formula

Let:
- $P_0$ = pot before betting on this street
- $S$ = effective stack (chips behind)
- $n$ = number of streets remaining, including this one
- $f$ = each bet as a fraction of the current pot

A called bet of $f$ times the pot grows the pot from $P$ to $P + 2fP$. Call the growth factor $g = 1 + 2f$, so each bet is $f = (g-1)/2$ of the pot. The only question is which $g$ gets everyone all-in on the last street; open the derivation to see where the answer comes from.

> **Derivation (the geometric growth factor):** After $n$ called bets the pot is $P_0\,g^n$. Both players paid equally for the growth, so each has put in $(P_0\,g^n - P_0)/2$. "All-in on the last street" means that equals the stack $S$:
>
> $$\frac{P_0\,(g^n - 1)}{2} = S \;\Longrightarrow\; g^n = 1 + \frac{2S}{P_0} = 1 + 2\,\text{SPR},$$
>
> where $\text{SPR} = S/P_0$ is the **stack-to-pot ratio**. Equivalently, the final pot $P_0 + 2S$ is $(1 + 2\,\text{SPR})$ times the starting pot, reached in $n$ equal steps.

$$\boxed{g = \left(1 + 2\,\text{SPR}\right)^{1/n}, \qquad \text{bet each street} = \frac{g - 1}{2} \times P_{\text{current}}}$$

### Worked Example

**Setup:** Pot = \$100, effective stacks = \$1,300 (SPR = 13), 3 streets remaining.

$$g = (1 + 2 \times 13)^{1/3} = 27^{1/3} = 3$$

$$\text{Bet each street} = \frac{3 - 1}{2} \times P = 1.0 \times P \quad \text{(pot-sized)}$$

| Street | Current pot | Geometric bet | New pot after call | Behind after call |
|---|---|---|---|---|
| Flop | \$100 | \$100 | \$300 | \$1,200 |
| Turn | \$300 | \$300 | \$900 | \$900 |
| River | \$900 | \$900 — all-in | \$2,700 | \$0 |

Three pot-sized bets put in exactly 13 starting pots. Most SPRs don't give round numbers. At SPR 8 over three streets, $g = 17^{1/3} \approx 2.571$, so each bet is about **78.6%** of the pot: \$78.60 into \$100, then about \$202 into \$257, then a \$519 river shove into \$661 that is itself 78.6% of the pot. The figure compares that path with other constant sizes:

![Chips behind after each street for a 100-dollar pot and 800-dollar stacks when the same fraction of the pot is bet and called on flop, turn and river. At 33% pot 619 dollars are still behind after the river and at 50% pot 450 dollars; at 78.6% pot, the geometric size, the stack reaches zero exactly on the river; at 100% pot the stack runs out early and the river shove is only 400 dollars into 900.](/courses/poker-theory/geometric-sizing.svg)

**Pitfall:** Don't take the $n$th root of the SPR itself. $g = \text{SPR}^{1/n}$ only grows the pot to *one stack*: at SPR 8 over three streets it gives 50% bets, and after the river bet each player still has \$450 of their \$800 behind — with no street left to bet it on.

### Geometric Sizing Reference Table

| SPR | Streets ($n$) | $g = (1 + 2\,\text{SPR})^{1/n}$ | Bet as % of pot |
|---|---|---|---|
| 1.5 | 2 | $\sqrt{4} = 2.00$ | 50% |
| 4 | 2 | $\sqrt{9} = 3.00$ | 100% (pot-sized) |
| 7.5 | 2 | $\sqrt{16} = 4.00$ | 150% (overbet) |
| 3.5 | 3 | $8^{1/3} = 2.00$ | 50% |
| 8 | 3 | $17^{1/3} \approx 2.57$ | ~79% |
| 13 | 3 | $27^{1/3} = 3.00$ | 100% (pot-sized) |

**Key idea:** deep stacks (high SPR) require either more streets or larger bets to get all-in geometrically. Low-SPR spots get there with small bets on every remaining street — at SPR 3.5, three half-pot bets are enough.

---

## 4. Overbets

An **overbet** is a bet exceeding 100% of the pot. Against a 2× pot overbet:

$$\text{MDF} = \frac{P}{P + 2P} = \frac{1}{3} \approx 33\%$$

Villain must call only 33% of their range. This sounds like a gift to the defender, but the bettor's construction is equally constrained. The bluff *fraction* of your overbet range is the pot odds you lay the caller:

$$\text{bluff fraction} = \frac{B}{P + 2B} = \frac{2P}{5P} = 40\%$$

So about 40% of your overbet range must be bluffs (a 3:2 value-to-bluff ratio) to remain unexploitable. The same formula sets the mix at every size:

![Stacked bars showing the value and bluff shares of a balanced betting range at bet sizes of 33, 50, 75, 100, 150 and 200% of the pot. The bluff share rises from 20% through 25%, 30%, 33%, 38% to 40%, and the value to bluff ratio falls from 4 to 1 down to 1.5 to 1.](/courses/poker-theory/bet-composition-vs-size.svg)

That is a demanding requirement. Overbets only make sense when your range can actually supply that many strong bluff candidates. (The defender's maximum fold frequency here is $\alpha = 2P/3P = 67\%$ — a fold frequency, which is not the same as your bluff share.)

**When to overbet:**

1. **Nut-heavy river range.** When you have significantly more nutted combos than villain, you can bet large and force a very low MDF. Every call extracts enormous value; every fold profits your bluffs.
2. **Range advantage on a specific texture.** If the board connects almost entirely with your range (you hold all the flushes; villain cannot), you can exploit the asymmetry with an overbet.
3. **Setting up a river overbet.** A small turn bet denies equity cheaply; then when draws miss, the river overbet leverages a suddenly nut-heavy range.

**When not to overbet:** when your range is balanced or merged, or when villain's range contains many nutted hands too. Overbetting into a strong calling range is simply expensive.

---

## 5. Protection Bets

A **protection bet** is a small bet made primarily to deny equity to drawing hands — not for immediate value extraction and not for high fold equity.

**Example:** You hold $K\clubsuit Q\clubsuit$ on a $K\heartsuit 8\heartsuit 5\spadesuit$ board. You have top pair but the board is wet with flush draws and open-ended straight draws. Checking gives villain a free card to improve. A 25–33% pot bet charges the draw to continue.

Protection bets are common:
- On early streets with a vulnerable top-pair or over-pair hand
- Out of position, where you cannot control the price villain gets on future streets
- On boards where a single turn or river card dramatically changes who is ahead

**Caveat:** at pure GTO equilibrium, equity denial happens through correct range-wide betting frequencies — not by targeting draws specifically. Protection bets are best understood as an **exploitative adjustment** against opponents who check back draws and take free cards when you check. In practice they have positive EV against most opponents, but you should not confuse them with a GTO concept.

---

## 6. IP vs OOP Sizing

**In position (IP):** the bettor acts last, so they control the price of information on future streets. IP players can use larger sizes more freely:
- They see villain's action before committing chips
- They can bet any size on later streets without fearing an immediate raise
- Range advantages are easier to leverage when you have the informational edge

**Out of position (OOP):** the bettor acts first, giving villain the option to raise. OOP players default to smaller sizes:
- A large OOP bet leaves the bettor vulnerable to a raise, forcing them to commit or fold at a disadvantage
- Balancing large OOP bets across all board textures is difficult without a solver — the ranges required are narrow
- Smaller OOP bets limit the maximum check-raise damage

**Practical defaults:** OOP, default to 33–50% pot unless you have a specific, strong reason to deviate. IP, larger sizes (75%+) become viable on boards where you have a clear range advantage.

```mermaid
flowchart TD
    A["What is my range?"] --> B{"Polarised?\nnuts and bluffs"}
    A --> C{"Merged?\nmedium hands"}
    B -->|Yes| D["Use large bets\n75% pot or more"]
    C -->|Yes| E["Use small bets\n25 to 50% pot"]
    D --> F{"Planning to\nget all-in?"}
    E --> F
    F -->|Yes| G["Geometric sizing\ng = (1 + 2 SPR) to the 1 over n\nbet = g minus 1 over 2 times pot"]
    F -->|No| H["Bluff-to-value ratio\nbluffs = value times alpha\nalpha = B over (P+B)"]
```

---

## Recap

- **Polarised ranges** (nuts + bluffs) → large bets (75%–150% pot) to maximise fold equity and extract maximum value from calls.
- **Merged ranges** (medium hands) → small bets (25%–50% pot) to get called by hands you beat without folding them out.
- **Geometric sizing** $g = (1 + 2\,\text{SPR})^{1/n}$: bet $(g-1)/2 \times P_{\text{current}}$ on each of $n$ streets so the last bet is all-in. SPR 13 over 3 streets → $g = 3$ → pot-sized every street; SPR 8 → about 79% pot.
- **Overbets** (>100% pot) exploit nut-heavy range advantages on the river; a 2× pot bet needs a bluff fraction of $B/(P+2B) = 40\%$ (a 3:2 value-to-bluff ratio) — only viable when your range can supply that many strong bluffs.
- **Protection bets** are small, early-street bets to deny equity cheaply; they are an exploitative adjustment, not a pure GTO construct.
- **IP vs OOP**: in position can use larger sizes more freely; out of position should default to 33–50% pot.

**Next:** [Module 14 — Bet Sizing Quiz](../14-bet-sizing-quiz/) drills geometric sizing, MDF-by-bet-size, and polarised-versus-merged sizing decisions on randomised numbers; then [Module 15 — Board Texture Analysis](../15-board-texture-analysis/) applies these sizing principles to specific board types — how wet, dry, connected, and paired boards change which ranges and sizes are appropriate on each street.
