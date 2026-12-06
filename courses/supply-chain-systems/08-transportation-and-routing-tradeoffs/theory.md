# Mode Choice

Transportation modes trade cost, speed, reliability, capacity, flexibility, and emissions.

| Mode | Strength | Weakness |
|---|---|---|
| ocean | low cost per unit | slow and disruption-prone at ports |
| rail | efficient over land | less flexible routing |
| truck | flexible and fast regionally | driver, fuel, and congestion exposure |
| air | fastest | expensive and emissions-intensive |
| parcel | high service granularity | costly for bulky or low-margin goods |

## Consolidation

Consolidation lowers transportation cost per unit but can increase waiting time and inventory. The economic question is whether saved freight cost exceeds extra holding cost, delay cost, and service risk.

## Service promises

A delivery promise is a capacity commitment. If marketing promises two-day delivery everywhere, operations must hold more inventory near demand, use faster modes, or accept more expediting.

## Routing constraints

Real routing is constrained by vehicle capacity, driver hours, appointment windows, hazardous-material rules, temperature control, and delivery sequencing.

Even simple route changes can shift cost between teams. A full-truckload plan may minimize transport cost while forcing stores to receive awkward quantities or warehouses to hold too much inventory.

## Emissions

Supply-chain emissions analysis distinguishes scope 1, scope 2, and scope 3. Transportation often lives in scope 3 for shippers using carriers. A rigorous decision compares emissions per unit delivered, not only total emissions, and includes service and inventory consequences.

## Shipment size is an inventory decision

How often to ship on a lane is the EOQ problem of module 09 with freight in place of setup cost. Suppose a lane carries $D$ units a year, each shipment costs a fixed $K$ (a truck hire), and holding a unit for a year costs $h$. Shipping $Q$ units at a time costs $DK/Q$ in freight and $hQ/2$ in average cycle stock at the destination, so the best shipment size is $\sqrt{2DK/h}$, capped at the vehicle's capacity. Two consequences are useful.

- High-value goods (large $h$) should ship in smaller, more frequent loads, even at a higher freight cost per unit. Low-value, bulky goods should ship full.
- If the formula says to ship more than a truckload, ship full trucks; if it says much less, LTL or consolidation with other flows is usually better than a lightly loaded truck.

## Reliability is worth as much as speed

A mode's average transit time sets pipeline stock; its variability sets safety stock. From module 03, $\sigma_{LTD} = \sqrt{\bar L\sigma_d^2 + d^2\sigma_L^2}$, so a mode that is a day slower but much more predictable can need less total inventory. Compare modes on both the mean and the standard deviation of transit time, measured on your own shipments: published schedules describe the plan, not the distribution.

## Network design in one paragraph

Combining the pieces gives the classic shape of distribution-network cost as a function of the number of warehouses. Inbound transport (bulk, often TL) falls slightly as you add warehouses; outbound transport (smaller, local shipments) falls steeply, because each customer is closer; facility cost rises roughly linearly; and safety stock rises with roughly the square root of the number of locations, because pooling is lost. Total cost is U-shaped, and service time falls monotonically. The right number depends on which customer promise the business has decided to keep.
