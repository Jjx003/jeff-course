# Transportation and Routing Tradeoffs

Transportation is where a network design turns into a customer's delivery date, and where a large share of logistics cost and emissions sits. Each decision trades money against time: the cheap way is usually slow, and slow means more inventory in the pipeline, more safety stock, and a later answer to the customer. This module gives you three calculations that settle most of those trades: the value of time in transit, the truckload versus less-than-truckload break-even, and the savings from combining stops on a route.

![Transportation mode tradeoffs from slower lower-cost modes to faster higher-cost modes](/courses/supply-chain-systems/transportation-tradeoffs.svg)

## Modes

The figure orders the main modes from slow and cheap to fast and expensive.

| Mode | Typical strength | Typical weakness |
|---|---|---|
| Ocean | Lowest cost per tonne-km for long distances | Slow; port congestion and schedule unreliability |
| Rail | Efficient for heavy flows over land | Fixed network; needs drayage at both ends |
| Truckload (TL) | Fast, door-to-door, flexible | Cost per unit rises sharply when the truck is not full |
| Less-than-truckload (LTL) | Pays only for the space used | Slower and less reliable: freight is cross-docked through terminals |
| Parcel | Fine-grained, fast, tracked | Expensive per kilogram for anything bulky |
| Air | Fastest over long distances | Most expensive per kilogram and most emissions-intensive per tonne-km |

The right mode is not the cheapest on the freight invoice; it is the cheapest once the cost of time is included.

## Time in transit is inventory

By Little's law (module 01), goods in transit are inventory you may own and must finance. A slower mode adds holding cost in proportion to the value of the goods and the days saved.

> **Derivation (break-even unit value for a faster mode):** Let a faster mode cost $\Delta f$ more per unit and save $\Delta t$ days. Holding a unit of value $v$ for a day costs $v\,r/365$ at an annual holding rate $r$. The faster mode pays for itself on pipeline holding alone when
>
> $$v\,r\,\frac{\Delta t}{365} \ge \Delta f \quad\Longleftrightarrow\quad v \ge \frac{365\,\Delta f}{r\,\Delta t}.$$
>
> With an illustrative air premium of \$3 per unit, a 30-day saving (5 days by air against 35 by sea), and $r = 25\%$: $v \ge 365 \times 3 / (0.25 \times 30) = \text{\textdollar}146$.

On pipeline holding alone, then, air beats ocean for items worth more than about \$146 a unit under these assumptions. Two further effects push the break-even lower. Shorter and more reliable lead times reduce safety stock (module 03), and a shorter pipeline reacts faster to changes in demand, so less stock goes obsolete. That is why smartphones and pharmaceuticals fly, and furniture and grain sail.

> **Key idea:** Price time explicitly. The question "can we afford air freight?" is really "is this product worth more than the break-even value?", and the break-even falls as holding rates, lead-time variability, and obsolescence risk rise.

## Truckload versus less-than-truckload

Within trucking, the main decision is whether to buy a whole truck or pay for part of one. A **truckload** (TL) shipment hires a whole truck for a lane at a roughly flat price, whatever is in it. A **less-than-truckload** (LTL) carrier consolidates many shippers' freight through terminals and prices by weight, distance, and freight class, usually per **hundredweight** (cwt, 100 lb), with lower rates at higher weight breaks.

![Shipment cost against weight for one 800-mile lane. The full-truckload line is flat at 2,000 dollars. The LTL line rises in segments with flat steps before each weight break and crosses the truckload line at about 11,100 pounds, above which the truckload is cheaper.](/courses/supply-chain-systems/08-tl-vs-ltl.svg)

The figure uses an illustrative tariff for one 800-mile lane: TL at \$2,000 flat; LTL at \$30, \$24, \$18, and \$14 per cwt at the 0, 5,000, 10,000, and 20,000 lb breaks, with a \$150 minimum charge. Two features of real LTL pricing show up.

- **Weight breaks.** A 4,000 lb shipment at \$30/cwt costs \$1,200. A 9,000 lb shipment at \$24/cwt would cost \$2,160.
- **Deficit weighting.** Carriers bill a shipment at the next break's weight if that is cheaper. The 9,000 lb shipment billed as 10,000 lb at \$18/cwt costs \$1,800, so it does. That is what produces the flat stretches just below each break.

Above 10,000 lb the LTL cost is \$0.18 per pound, so it crosses the \$2,000 truckload at $2{,}000 / 0.18 \approx 11{,}100$ lb. Heavier shipments should go as truckloads, even partly empty ones.

> **Pitfall:** Comparing modes on cost per pound shipped rather than cost per shipment. A truck carrying 15,000 lb looks "60% empty" and wasteful, but here it is still \$700 cheaper than LTL. Utilisation is a means; cost and service are the ends.

## Consolidation

Consolidating shipments moves them into cheaper regimes. Suppose three stores on the same corridor each need 4,000 lb this week. Separately, they ship LTL at \$1,200 each, \$3,600 in total. One multi-stop truckload costs \$2,000 plus, say, \$150 for each extra stop, \$2,300 in total: a saving of \$1,300.

Consolidation is not free. To fill the truck, the earliest-ready shipment waits for the others, and the stores may receive larger, less frequent deliveries, which raises their cycle stock. The decision rule is the same as for modes: consolidate when the freight saving exceeds the added holding and delay cost. Pool points, milk runs (one truck collecting from several suppliers), and scheduled shipping days are all ways of consolidating without long waits.

## Routing: the savings idea

When one vehicle serves several customers, the order of stops matters. Finding the shortest set of routes, subject to vehicle capacity and time windows, is the **vehicle routing problem**. It is computationally hard in general, but a 1964 heuristic by Clarke and Wright captures its core trade-off in one formula.

> **Derivation (the Clarke-Wright saving):** Serving customers $i$ and $j$ on separate out-and-back trips from depot 0 costs $2d_{0i} + 2d_{0j}$. Serving them on one trip, $0 \to i \to j \to 0$, costs $d_{0i} + d_{ij} + d_{0j}$. The difference is the **saving**
>
> $$s_{ij} = d_{0i} + d_{0j} - d_{ij}.$$
>
> With $d_{0A} = 40$, $d_{0B} = 50$, and $d_{AB} = 30$ miles, separate trips cover 180 miles and the combined trip 120: a saving of $40 + 50 - 30 = 60$ miles.

The heuristic computes all savings, sorts them from largest to smallest, and merges routes in that order whenever the merge respects capacity and time constraints. Large savings come from customers that are far from the depot and close to each other, which matches intuition: link the distant cluster first. Commercial routing software does much more (driver-hours rules, time windows, traffic, multiple depots), but savings logic still underlies how dispatchers think.

## Service promises are capacity commitments

A delivery promise is a transportation and inventory decision in disguise. Promising two-day delivery to every customer in a country forces either inventory in many regional locations (losing the pooling benefit from module 03) or fast, expensive modes from a few central ones. Promising five days allows one national distribution centre and ground transport. The marketing value of the faster promise has to be compared with that cost, and the comparison is often made only after the promise is public.

## Emissions

Mode choice is usually the largest single lever on transport emissions: moving a tonne a kilometre by long-haul air freight emits about 33 times as much as by an average container ship, using the UK government's 2025 conversion factors (0.53 against 0.016 kg CO2e per tonne-km). Module 11 shows the numbers. Transport bought from carriers sits in the shipper's Scope 3 emissions. Compare options per unit delivered, with the inventory and service consequences included, rather than on total emissions, which can be lowered by shipping less.

## Self-test

1. An air premium is \$5 per unit and air saves 20 days. At a 30% holding rate, what unit value makes air break even on pipeline holding? *($365 \times 5 / (0.30 \times 20) \approx \text{\textdollar}304$.)*
2. Under the figure's tariff, what does a 6,000 lb LTL shipment cost, and what does a 19,000 lb one cost? *(6,000 lb at \$24/cwt = \$1,440; for 19,000 lb, \$18/cwt gives \$3,420 but billing as 20,000 lb at \$14/cwt gives \$2,800, so \$2,800. Both compare with the \$2,000 truckload, which wins for the second.)*
3. Depot-to-customer distances are 60 and 70 miles and the customers are 100 miles apart. What is the Clarke-Wright saving? *(60 + 70 - 100 = 30 miles.)*
4. Why does a faster mode reduce safety stock as well as pipeline stock? *(Safety stock scales with the standard deviation of lead-time demand, which shrinks with a shorter and usually more reliable lead time.)*
