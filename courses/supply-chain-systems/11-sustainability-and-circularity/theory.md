# Scope and Traceability

Greenhouse-gas accounting commonly separates:

- scope 1: direct emissions from owned or controlled operations
- scope 2: purchased electricity, steam, heating, and cooling
- scope 3: upstream and downstream value-chain emissions

For many firms, scope 3 dominates. That means supplier data quality, product design, and logistics choices matter.

## Functional units

Compare environmental impact using functional units. Examples:

- kg CO2e per delivered case
- kg CO2e per usable machine-hour
- liters of water per kilogram of finished product
- percent recycled content per compliant unit

Without a functional unit, teams can improve a metric by shifting volume or outsourcing the footprint.

## Circularity

Circular supply chains design for repair, reuse, remanufacturing, recycling, and recovery.

Circularity requires reverse logistics and quality sorting. A returned item is not automatically reusable. The system must decide whether to inspect, refurbish, harvest parts, recycle, or dispose.

## Tradeoffs

Sustainability decisions can conflict with cost, resilience, and service. Air freight may protect customer service but raise emissions. Local sourcing may reduce transport emissions but increase production energy use. Reusable packaging may require reverse flows and cleaning capacity.

A rigorous approach quantifies tradeoffs and makes the value judgment explicit.

## The fifteen Scope 3 categories

The GHG Protocol's Corporate Value Chain (Scope 3) Standard splits Scope 3 into eight upstream and seven downstream categories. Knowing them helps you see which ones a supply-chain decision touches.

| Upstream | Downstream |
|---|---|
| 1. Purchased goods and services | 9. Downstream transportation and distribution |
| 2. Capital goods | 10. Processing of sold products |
| 3. Fuel- and energy-related activities not in Scope 1 or 2 | 11. Use of sold products |
| 4. Upstream transportation and distribution | 12. End-of-life treatment of sold products |
| 5. Waste generated in operations | 13. Downstream leased assets |
| 6. Business travel | 14. Franchises |
| 7. Employee commuting | 15. Investments |
| 8. Upstream leased assets | |

For a manufacturer, category 1 is usually the largest; for a maker of energy-using products (cars, appliances, servers), category 11 can dwarf everything else, which is why product efficiency is a supply-chain sustainability lever too.

## Allocating a shared vehicle

A carrier's truck carries several shippers' freight, so its emissions must be shared. The standard allocation is by tonne-kilometres: each shipper is charged in proportion to the weight it shipped times the distance that weight travelled.

> **Derivation (tonne-km allocation):** A truck emits $E$ kg CO2e on a route. Shipper $i$ sends $w_i$ tonnes a distance $d_i$ along it. Shipper $i$'s share is
>
> $$E_i = E \cdot \frac{w_i d_i}{\sum_j w_j d_j}.$$
>
> If the truck emits 900 kg, shipper A sends 8 tonnes 500 km and shipper B 4 tonnes 250 km, the tonne-km are 4,000 and 1,000, so A is charged 720 kg and B 180 kg. Using an average tonne-km factor, as in the main article, is the same calculation with the vehicle's typical load and route already folded in.

The method has a known side effect: a lightly loaded vehicle's emissions are spread over fewer tonne-km, so the factor per tonne-km is higher. Load factor is therefore part of the emission factor, which is why consolidation (module 08) reduces emissions as well as cost.

## Spend-based versus activity-based estimates

A spend-based estimate multiplies money spent by an industry-average intensity: \$200,000 of purchased plastic parts at, say, 0.8 kg CO2e per dollar gives 160 tonnes. It is quick, covers everything, and needs no supplier cooperation, but it cannot distinguish a low-emission supplier from a high-emission one at the same price, and it moves with prices rather than with physical change. A 10% price rise "raises" emissions by 10%.

Activity-based estimates use physical quantities (kilograms of resin, kilowatt-hours, tonne-km), and supplier-specific estimates use the supplier's own measured footprint. The usual strategy is to start spend-based for completeness, then replace the largest categories with activity or supplier data, tracking the share of the inventory covered by each data type. That coverage figure is as important as the total, because it says how much of the total reflects decisions rather than averages.

## Circularity metrics

Simple circularity metrics follow from the material flow in the main article. The **collection rate** is the fraction of products sold that come back; the **recovery yield** is the fraction of collected units that are reused, remanufactured, or recycled; and the circular share is their product. When comparing strategies, track both: a high yield on a low collection rate, or the reverse, gives a small circular share. Value retention matters too: one remanufactured unit typically keeps far more of the original product's value and embodied emissions than the same mass sent to recycling.
