# Production Planning, MRP, and Bottlenecks

A production plan says what the factory will build and when. Two things can make it impossible: the materials are not there in time, or the capacity is not there to do the work. This module covers the standard tool for the first problem, material requirements planning (MRP), and the standard way of thinking about the second, the bottleneck. In between sits the oldest formula in operations management, the economic order quantity, which decides how big each batch should be and turns out to interact with the bottleneck in a way that local cost accounting misses.

## Dependent demand and MRP

A bicycle factory forecasts demand for bicycles. It does not need to forecast demand for wheels: every bicycle needs two, so wheel demand is *calculated* from the bicycle plan. That is the central distinction of production planning.

> **Definition:** **Independent demand** comes from outside the firm and must be forecast (finished bicycles). **Dependent demand** is derived from the production plan of a parent item through the **bill of materials** (BOM), the list of components and quantities each item needs (two wheels per bicycle). MRP computes dependent demand rather than forecasting it.

Joseph Orlicky's 1975 book *Material Requirements Planning* codified the method that practitioners, Orlicky among them, had developed on early business computers in the 1960s. The inputs are a **master production schedule** (MPS) of finished goods by week, the BOM, inventory records, and lead times. For each component, MRP runs the same five steps:

1. **Gross requirements**: explode the parent's planned production through the BOM.
2. **Projected available**: start from on-hand stock, add scheduled receipts (orders already placed), and subtract gross requirements week by week.
3. **Net requirements**: whenever projected available would go below the safety stock (zero here), the shortfall is a net requirement.
4. **Planned order receipts**: cover each net requirement with an order arriving that week, sized by a lot-sizing rule (here **lot-for-lot**: exactly the net requirement).
5. **Planned order releases**: offset each planned receipt earlier by the component's lead time. That is when the order must be placed.

## A worked MRP record

Product X uses 2 units of component C. The MPS builds 100 X in week 2, 150 in week 4, and 120 in week 6. Component C has 250 on hand, a scheduled receipt of 100 arriving in week 3, a lead time of 2 weeks, no safety stock, and lot-for-lot ordering.

| Week | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Gross requirements (2 × X) | 0 | 200 | 0 | 300 | 0 | 240 |
| Scheduled receipts | | | 100 | | | |
| Projected available (start 250) | 250 | 50 | 150 | 0 | 0 | 0 |
| Net requirements | | | | 150 | | 240 |
| Planned order receipts | | | | 150 | | 240 |
| Planned order releases | | 150 | | 240 | | |

Read it row by row. Week 2 uses 200 of the 250, leaving 50. The scheduled receipt brings that to 150 in week 3. Week 4 needs 300, so 150 is short: a net requirement, covered by a planned receipt of 150 in week 4, which must be released 2 weeks earlier, in week 2. Week 6's 240 is handled the same way, released in week 4.

> **Key idea:** MRP is bookkeeping, not optimisation. Its value is that it makes every component's need traceable to a parent's plan, so a change in the MPS propagates instantly and consistently down the BOM. Its weakness is that it assumes the lead times and capacities it is given, which is where the rest of this module comes in.

> **Pitfall:** Classic MRP plans against **infinite capacity**: it will happily release orders that require 130 hours of work from a machine that has 80. Material feasibility is checked; capacity feasibility is not. Rough-cut capacity planning and finite scheduling exist to catch this, and a plan that skips them is a wish.

## How big should a batch be?

Every time a machine switches products it pays a **setup**: cleaning, tool changes, calibration, first-article inspection. Large batches spread that cost over more units but hold more inventory. The trade-off was first written down by Ford Whitman Harris, an engineer who had worked at Westinghouse, in a 1913 article titled "How Many Parts to Make at Once". The same model governs purchase orders, where the fixed cost is ordering and receiving.

Let annual demand be $D$ units, each setup (or order) cost $S$, and holding a unit for a year cost $h$. Producing in batches of $Q$ means $D/Q$ setups a year and an average inventory of $Q/2$ (it falls steadily from $Q$ to 0 between batches).

> **Derivation (the economic order quantity):** Annual cost is setup cost plus holding cost:
>
> $$TC(Q) = \frac{DS}{Q} + \frac{hQ}{2}.$$
>
> Setting the derivative to zero, $-DS/Q^2 + h/2 = 0$, gives
>
> $$Q^* = \sqrt{\frac{2DS}{h}}, \qquad TC(Q^*) = \sqrt{2DSh}.$$
>
> At $Q^*$ the two cost terms are equal: each is $\sqrt{DSh/2}$. Dividing $TC(Q)$ by $TC(Q^*)$ gives the sensitivity formula
>
> $$\frac{TC(Q)}{TC(Q^*)} = \frac{1}{2}\left(\frac{Q}{Q^*} + \frac{Q^*}{Q}\right).$$

With $D = 12{,}000$ units a year, $S = \text{\textdollar}150$ per setup, and $h = \text{\textdollar}2$ per unit-year, $Q^* = \sqrt{2 \times 12{,}000 \times 150 / 2} \approx 1{,}342$ and the minimum annual cost is about \$2,683.

![Annual ordering cost, holding cost, and total cost against batch size. Ordering cost falls as a hyperbola, holding cost rises linearly, and the total has a flat-bottomed minimum at 1,342 units costing 2,683 dollars per year. A batch of 1,000 costs 4 percent more and a batch of 2,683 costs 25 percent more.](/courses/supply-chain-systems/09-eoq-cost.svg)

The curve is remarkably flat near its minimum. A batch of 1,000 costs only 4% more; even doubling the batch to 2,683 costs only 25% more. That flatness is why EOQ survives rough estimates of $S$ and $h$: an error of a factor of two in $S$ changes $Q^*$ by only $\sqrt 2$, and the cost by about 6%.

## The bottleneck

A plant is a chain of resources, and its output is limited by the slowest one.

> **Definition:** The **bottleneck** is the resource whose capacity limits the throughput of the whole system. If three stations in sequence can process 60, 45, and 55 units an hour, the line produces at most 45 an hour, and the middle station is the bottleneck.

The consequences are counter-intuitive for anyone trained on local efficiency. Raising station 1 to 80 units an hour adds nothing: it only builds a pile in front of station 2. An hour lost at the bottleneck is an hour lost for the entire plant; an hour saved at a non-bottleneck is a mirage. Eliyahu Goldratt's 1984 novel *The Goal* turned this into the **theory of constraints** and its five focusing steps:

1. **Identify** the constraint.
2. **Exploit** it: never let it idle, starve, or work on defective parts.
3. **Subordinate** everything else to it: release work at the pace the bottleneck can absorb.
4. **Elevate** it: add capacity there, and only there.
5. **Repeat**: once it is relieved, a new resource becomes the constraint.

Now return to batch sizes. Setup time at a non-bottleneck is free, since it has spare hours anyway, so small batches there cost nothing. Setup time at the bottleneck is throughput lost. Suppose the bottleneck runs three products, each needing 200 units a week at 0.1 hours per unit, so 60 hours of processing out of 80 available. Each setup takes 2 hours. Running each product once a week uses 6 hours of setups; that leaves 14 hours spare. Running each product four times a week would need 24 hours of setups, exceeding the 20 available: the plant would fall behind demand. At most 3 cycles a week fit (18 hours), so batches cannot go below about 67 units. The right batch size is a property of the bottleneck, not of each work centre's cost accounting.

## Little's law on the shop floor

The same law that sized pipeline stock in module 01 links the three numbers every plant manager watches: **work in process** (WIP), **throughput**, and **flow time**:

$$\text{WIP} = \text{throughput} \times \text{flow time}.$$

A line that produces 50 units an hour with 600 units of WIP has a flow time of $600 / 50 = 12$ hours. If you release less work, so WIP falls to 300 while the bottleneck stays busy, throughput stays at 50 and the flow time halves to 6 hours. Excess WIP does not increase output once the bottleneck is fully fed; it only lengthens lead times and hides problems. That is the quantitative core of pull systems such as kanban and CONWIP, which cap WIP deliberately.

## Self-test

1. In the MRP record, suppose the scheduled receipt in week 3 slips to week 5. What changes? *(Projected available goes 250, 50, 50; week 4 then has a net requirement of 250, released in week 2. In week 5 the late receipt of 100 arrives and sits in stock, so week 6 nets to 140, released in week 4.)*
2. Demand is 8,000 units a year, a setup costs \$250, and holding costs \$4 a unit-year. What is the EOQ and its annual cost? *($\sqrt{2 \times 8{,}000 \times 250/4} = 1{,}000$; $\sqrt{2 \times 8{,}000 \times 250 \times 4} = \text{\textdollar}4{,}000$.)*
3. A line has 1,200 units of WIP and a flow time of 30 hours. What is its throughput? *(40 units an hour.)*
4. A non-bottleneck machine is idle 30% of the time. A manager proposes larger batches there to cut setup cost. Does that help the plant's output? *(No: setups there cost no throughput. Larger batches only add WIP and flow time.)*
