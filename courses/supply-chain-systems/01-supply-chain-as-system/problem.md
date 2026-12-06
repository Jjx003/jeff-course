# Supply Chains as Coupled Systems

A purchasing manager finds a supplier that quotes \$9.20 a unit for a part you currently buy at \$10.00. That is an 8% saving on a part you buy 52,000 of a year, or \$41,600. The decision looks obvious, and in many companies it is made on exactly that arithmetic.

This module is about why the arithmetic is incomplete. The cheaper supplier is farther away, so the part spends longer in transit, and you have to own it while it travels. Its lead time is less predictable, so you hold more safety stock. Its freight costs more. By the end of the module you will have priced all of that and found that the 8% saving is really about 2%, before you have said anything about the risk of an ocean lane closing. More importantly, you will have a way of looking at a supply chain that finds these hidden couplings before they surprise you.

![Supply chain system map](/courses/supply-chain-systems/supply-chain-system-map.svg)

## What a supply chain is

A supply chain is the set of organisations, facilities, and decisions that turn uncertain customer demand into delivered product. It is tempting to draw it as a line from supplier to factory to warehouse to store. The picture above is closer to the truth: material moves downstream, information about demand moves upstream, money moves in both directions, and each stage makes decisions with a delay and with only part of the picture.

> **Definition:** A **node** is a place where material waits or is transformed: a supplier, plant, port, distribution centre, or store. An **arc** is a route material takes between two nodes, with a **capacity** (units per period) and a **lead time** (periods from dispatch to arrival). A **buffer** is anything that absorbs a mismatch between supply and demand: inventory, spare capacity, spare time, or a qualified alternative.

With that vocabulary you can sketch any supply chain as a directed graph: nodes as boxes, arcs as arrows labelled with capacity and lead time, buffers drawn at the nodes where they sit. This is the first thing to do with any supply-chain problem, before anyone proposes a solution. The sketch tells you where delays accumulate, where a single arc carries everything, and which node will feel a disruption first.

## Four flows, not one

A sketch that shows only boxes and arrows of material is missing most of what goes wrong. Every rigorous supply-chain model separates at least four flows.

- **Physical flow**: parts, products, containers, returns. It fails by being late, damaged, blocked, or sent to the wrong place.
- **Information flow**: forecasts, orders, inventory records, shipment status. It fails by being delayed, distorted, stale, or incompatible between systems.
- **Financial flow**: payments, credit terms, working capital, penalties. It fails when cash is tied up in inventory or a supplier runs out of money.
- **Risk flow**: exposure to shortages, quality escapes, policy changes, weather, and labour action. It fails through hidden concentration: many products depending on one plant, one port, or one sub-supplier nobody mapped.

The flows are coupled. A perfect forecast does not help if the supplier contract has no flexibility to act on it. A resilient dual-source plan can still fail if the second supplier's working capital runs out before your volumes arrive. Most expensive supply-chain mistakes are made by optimising one flow while ignoring its coupling to another, and the opening example is exactly that: a decision about the financial flow (unit price) that silently changes the physical and risk flows.

## Inventory in transit is inventory you own

Here is the first hidden coupling. If a part takes 8 weeks to arrive and you use 1,000 a week, how many are on the water at any moment? The answer is 8,000, and it does not depend on how you batch your orders.

> **Theorem (Little's law):** In any stable system, the average number of items inside equals the average rate at which they pass through times the average time each one spends inside: $L = \lambda W$. John Little published the general proof in 1961. It holds for any arrival pattern and any ordering discipline, which is why it applies to trucks, ships, work-in-process, and a hospital waiting room alike.

> **Derivation (pipeline stock from Little's law):** Treat the transit lane as the "system". Items enter at the throughput rate $\lambda = d$, the demand you are replenishing, in units per week. Each spends the lead time $W = L_{\text{lead}}$ weeks inside. So the average number inside is
>
> $$\text{pipeline stock} = d \times L_{\text{lead}}.$$
>
> With $d = 1{,}000$ units/week: a 2-week supplier keeps 2,000 units in the pipeline, an 8-week supplier keeps 8,000. If your terms mean you own goods from the moment they leave the supplier, all of that is your working capital.

Inventory costs money to hold: the capital tied up in it, storage, insurance, obsolescence, and shrinkage. Firms usually express this as a **holding rate**, a percentage of the unit value per year; 20 to 30% is a common planning assumption. At 25%, holding one \$10 part for a year costs \$2.50.

## Uncertainty during the lead time needs a buffer

The second hidden coupling is variability. Weekly demand is not exactly 1,000; suppose its standard deviation is 200 units. You decide to reorder when stock falls to some level, and then you wait one lead time for the order to land. Over that wait, demand is the sum of $L_{\text{lead}}$ uncertain weeks. If weeks are independent, variances add, so the standard deviation of demand over the lead time is $200\sqrt{L_{\text{lead}}}$.

To avoid running out in 95% of replenishment cycles, you hold extra stock equal to 1.645 of those standard deviations (1.645 is the 95th percentile of the standard normal; module 03 derives this properly). That **safety stock** is $1.645 \times 200 \times \sqrt{L_{\text{lead}}}$: about 465 units for the 2-week supplier and 931 for the 8-week one. Notice the square root: quadrupling the lead time only doubles the safety stock, because independent weekly surprises partly cancel. If the long lead time is also *unreliable*, the picture gets much worse, which module 03 shows.

## Pricing the decision

Now you have every term. Put each one on a per-unit basis by dividing annual costs by the 52,000 units used per year.

| Per unit sold | Near supplier (2 weeks) | Far supplier (8 weeks) |
|---|---|---|
| Unit price | \$10.00 | \$9.20 |
| Freight | \$0.15 | \$0.45 |
| Pipeline stock held | 2,000 units | 8,000 units |
| Holding on pipeline (25%/yr) | \$0.096 | \$0.354 |
| Safety stock held | 465 units | 931 units |
| Holding on safety stock | \$0.022 | \$0.041 |
| **Landed cost** | **\$10.27** | **\$10.05** |

![Stacked bars comparing per-unit landed cost of a near supplier at 10.27 dollars and a far supplier at 10.05 dollars. The far supplier's lower unit price is mostly offset by higher freight and much larger pipeline holding cost.](/courses/supply-chain-systems/01-landed-cost.svg)

The far supplier still wins, by about \$0.22 a unit, or roughly \$11,600 a year instead of the \$41,600 the price comparison promised. That is a quarter of the headline saving. Meanwhile the inventory you own rises from about \$24,700 (2,465 units at \$10) to about \$82,200 (8,931 units at \$9.20), so working capital rises by more than \$57,000. Cycle stock, the inventory between deliveries, is left out of both columns because it depends on order size rather than on the supplier.

> **Pitfall:** Unit price is the easiest number to see and the easiest to reward. A purchasing team measured only on price variance will reliably choose suppliers that make total cost, working capital, and risk worse. When you review a sourcing decision, ask for the landed-cost table, not the quote.

And the table still omits the largest term: what happens when the 8-week lane is disrupted. You now carry 8 weeks of exposure instead of 2, and a recovery that takes a month eats into every one of those 8,000 units in transit. Modules 06 and 10 put a number on that.

## Where variability enters, and where it is absorbed

You can now read the system map at the top of the page as a diagnostic. For each node and arc, ask three questions.

1. **Where does variability enter?** Customer demand, supplier yield, transit time, machine breakdowns, quality escapes, and policy changes are all sources.
2. **Where is it absorbed?** Each source needs a buffer somewhere: inventory, spare capacity, spare time, or an alternative route. An unbuffered source of variability is passed downstream (as late deliveries) or upstream (as erratic orders).
3. **Who decides, with what information, and how late?** Each decision-maker sees only part of the system and acts with a delay.

> **Definition:** The **decoupling point** is where the system switches from working to a forecast to working to a customer order. A snack brand decouples at finished-goods inventory: it makes to stock and ships from the shelf. A builder of custom industrial equipment decouples at raw materials or even at engineering capacity: nothing is built until an order arrives. Upstream of the decoupling point you live with forecast error; downstream you live with customer waiting time.

Moving the decoupling point is one of the most powerful design levers you have. Dell's build-to-order PCs in the 1990s moved it upstream to components, trading finished-goods inventory for a few days of customer lead time. Postponement strategies (keeping product generic until late, for example by printing country-specific labels in the regional warehouse) move it in the other direction for the final steps.

## Local objectives can damage the system

The last coupling is human. Each stage of a supply chain is usually run by a different team or company, measured on a different number.

- Purchasing, rewarded for unit price, lengthens lead times as above.
- A factory rewarded for utilisation runs large batches, which overfills warehouses and hides changes in demand.
- A sales team rewarded for quarterly volume pulls orders forward with promotions, which makes demand look more volatile than consumption is.
- A distributor that expects shortages over-orders to secure its share, which makes the shortage look worse to the supplier.

Each of these is locally rational. Together they produce the oscillating, over-stocked, under-served system that module 07 measures as the bullwhip effect.

> **Key idea:** A supply chain is a feedback system of coupled flows with delays. Most failures come from a decision that is optimal for one flow, one stage, or one metric and silently worse for the system. The habit this course builds is to price the couplings explicitly, as you just did for the supplier choice.

## Self-test

1. A distribution centre ships 600 pallets a day and pallets spend on average 4 days inside. How many pallets does it hold on average? *(2,400, by Little's law.)*
2. Lead time rises from 4 weeks to 9 weeks with independent weekly demand. By what factor does the safety stock for a fixed service level rise? *($\sqrt{9/4} = 1.5$.)*
3. In the supplier example, suppose the far supplier's freight rose from \$0.45 to \$0.70 per unit. Which supplier now has the lower landed cost? *(Near: the far landed cost becomes \$10.30 against \$10.27.)*
4. Name one buffer in the system map that is not inventory. *(Spare capacity, spare lead time, an alternate supplier or route, or a cash reserve.)*

The course follows the four flows through forecasting (02), service levels and safety stock (03), network capacity (04), inventory policies (05), sourcing (06), coordination (07), transportation (08), production (09), resilience (10), and sustainability (11).
