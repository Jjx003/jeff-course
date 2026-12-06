# Inventory Position Speed Drill

Every replenishment system, from a spreadsheet to an enterprise planning suite, rests on a handful of quantities: what is on the shelf, what is on order, what is owed to customers, and how those compare with a trigger level. Errors in this bookkeeping cause more real stockouts and overstocks than any subtle forecasting problem. This drill makes the arithmetic automatic so later modules can spend their attention on decisions. Read the short reference below first; every drill item uses one of its formulas.

## The three stock quantities

> **Definition:** **On-hand** inventory is what is physically available. **On-order** (or pipeline) inventory has been ordered but not received. **Backlog** is demand already accepted but not yet filled. **Inventory position** is
>
> $$IP = \text{on-hand} + \text{on-order} - \text{backlog}.$$

Inventory position is the right quantity to make ordering decisions on, because it counts everything that will be available to meet future demand without placing another order. Decide on on-hand alone and you will reorder for the same gap every period until the first order arrives, then drown in stock: the overshoot described in module 01.

## Continuous review: (s, Q)

In an **(s, Q) policy**, you watch inventory position continuously; whenever it falls to the **reorder point** $s$ or below, you order a fixed quantity $Q$. The reorder point must cover demand over the lead time $L$ plus a safety stock:

$$
s = dL + z\sigma_d\sqrt{L},
$$

where $d$ is mean demand per period, $\sigma_d$ its standard deviation, and $z$ the service factor from module 03 (1.645 for a 95% cycle service level).

![A 70-day simulation of an (s, Q) policy. The inventory position line jumps up by 200 units the moment each order is placed, whenever it touches the reorder point of 122. The on-hand line keeps falling for five more days and only jumps up when the order arrives, producing the familiar sawtooth.](/courses/supply-chain-systems/05-inventory-sawtooth.svg)

The figure simulates this policy with daily demand of mean 20 and standard deviation 6, a 5-day lead time, and $Q = 200$, so $s = 20 \times 5 + 1.645 \times 6 \times \sqrt 5 \approx 122$. Watch the two lines. The blue inventory position jumps by $Q$ the instant an order is placed and then falls with demand. The black on-hand line keeps falling for another five days, then jumps when the truck arrives. The order is triggered by the blue line crossing $s$; if it were triggered by the black line, a second order would be placed the next day for the same need.

> **Key idea:** The gap between the two lines is exactly the on-order quantity. When the position is right, the system is self-correcting: every order placed is already counted, so no gap is ever ordered twice.

## Periodic review: (R, S)

Many systems cannot watch continuously; they review every $R$ periods (a weekly order to a distributor, a delivery slot every Tuesday). In an **(R, S) policy** you review every $R$ periods and order enough to bring inventory position up to an **order-up-to level** $S$:

$$
\text{order} = S - IP, \qquad S = d(R + L) + z\sigma_d\sqrt{R + L}.
$$

The protection interval is $R + L$, not $L$: an order placed now must last until the order placed at the *next* review arrives, which is $R + L$ periods away. With $d = 20$, $\sigma_d = 6$, $R = 7$, and $L = 5$, $S = 240 + 1.645 \times 6 \times \sqrt{12} \approx 274$. If the position at review is 130, you order 144.

> **Pitfall:** Using $L$ instead of $R + L$ for a periodic-review system. With weekly review and a 2-day lead time, that understates the protection interval by a factor of 4.5 (2 days instead of 9) and the safety stock by a factor of about 2.1.

## Order size and pipeline stock

Two more quantities appear in the drill.

- **Pipeline stock** is $d \times L$ by Little's law (module 01): with 20 units a day and a 5-day lead time, 100 units are always in transit on average, regardless of $Q$.
- **Economic order quantity.** If each order costs $S_o$ to place (or each setup costs that much to run) and holding a unit costs $h$ per year, then with annual demand $D$ the order size that minimises ordering plus holding cost is $Q^* = \sqrt{2DS_o/h}$. Module 09 derives it. With $D = 12{,}000$, $S_o = \text{\textdollar}150$, and $h = \text{\textdollar}2$, $Q^* \approx 1{,}342$.
- **Days of supply** is on-hand divided by daily demand: 600 units at 40 a day is 15 days.

## How the drill works

Each round gives you 18 items in 4 minutes, drawn from: inventory position, reorder points, safety stock, order-up-to quantities, pipeline stock, days of supply, the critical ratio, and EOQ. Integer answers must be exact; items that involve square roots accept answers within about 2%, so a sensible mental approximation passes. The target is 85% accuracy. When an answer is wrong, read the explanation: it shows the formula with your numbers in it.
