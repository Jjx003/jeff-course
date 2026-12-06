# Sustainability, Traceability, and Circularity

For most companies that make or sell physical goods, the largest part of their climate footprint is not in their own buildings or vehicles. It is in their supply chain: the materials they buy, the factories that make their components, the carriers that move their goods, and what happens to products after customers are done with them. That makes sustainability a supply-chain design problem, decided by the same levers as cost and service: sourcing, product design, transport mode, inventory, and reverse logistics. This module gives you the accounting vocabulary, a way to compute transport emissions that you can check, and the arithmetic of circular supply chains.

![Circular supply chain loop with returns, sorting, remanufacturing, and recycling](/courses/supply-chain-systems/circular-supply-chain.svg)

## Scopes 1, 2, and 3

The standard accounting framework is the Greenhouse Gas Protocol, which sorts a company's emissions into three scopes.

> **Definition:** **Scope 1** emissions come from sources the company owns or controls: its boilers, furnaces, and vehicle fleet. **Scope 2** emissions come from generating the electricity, steam, heat, or cooling it buys. **Scope 3** is everything else in its value chain, upstream (purchased goods, transport it pays carriers for, business travel) and downstream (use of sold products, end-of-life treatment). The GHG Protocol's 2011 value-chain standard divides Scope 3 into 15 categories.

Scope 3 is where the weight is. In a June 2024 report with BCG, CDP found that the supply-chain emissions companies disclosed to it were on average 26 times their operational (Scope 1 and 2) emissions, and in retail the ratio was 92. The same report found companies about twice as likely to measure their operational emissions as their supply-chain ones.

> **Pitfall:** One company's Scope 3 is another company's Scope 1 or 2: your supplier's furnace is in its Scope 1 and your Scope 3. Totals across companies therefore double count, which is intended, because each company is meant to manage what it can influence. But it means Scope 3 cannot be added across firms to get a national or industry total, and a company can "reduce" its Scope 3 by switching to suppliers whose data is better rather than whose emissions are lower.

Mandatory disclosure is arriving unevenly. As of late 2026, California's SB 253 does not require Scope 3 for the 2026 reporting year, the state regulator has proposed a limited, five-category start from 2027, and litigation over the Scope 3 requirement continues. The EU narrowed which companies its Corporate Sustainability Reporting Directive covers in its 2025–26 simplification package. Check the current rules for any jurisdiction you report in; the direction of travel is more stable than the dates.

## Functional units

Before comparing two options, decide what you are comparing per.

> **Definition:** A **functional unit** is the unit of delivered service that an environmental comparison is normalised to: kg CO2e per delivered case, per usable machine-hour, per wash cycle, per kilometre of a tyre's life.

Without one, a team can improve its headline number by shifting volume, outsourcing a process, or shipping less, without making anything better. A reusable crate that needs washing and a return trip is better than a cardboard box only if its emissions *per delivery over its life* are lower, which depends on how many trips it survives.

## Transport emissions you can compute

The basic method for freight is activity-based: multiply the tonnes moved by the kilometres travelled by an **emission factor** for the mode, in kg CO2e per tonne-km.

$$
\text{emissions} = \text{tonnes} \times \text{km} \times \text{factor}.
$$

![Horizontal bars on a log scale showing kilograms of CO2e to move one tonne 1,000 km: bulk carrier 3.5, container ship 16.1, freight rail 27.2, long-haul heavy truck 105, long-haul air freight 531, and air with the radiative-forcing uplift 899.](/courses/supply-chain-systems/11-freight-emission-factors.svg)

The factors in the figure come from the UK government's 2025 conversion factors for ocean and air, and from New Zealand's 2026 Measuring Emissions guide for truck and rail, both as tabulated in that guide. National fleets differ, so use factors for the place and year you report; the *ratios* between modes are the robust lesson.

Consider shipping 10 tonnes of goods (5,000 units of 2 kg) from East Asia to Europe.

- **By air**, about 9,000 km: $10 \times 9{,}000 \times 0.531 \approx 47{,}800$ kg CO2e, or about 9.6 kg per unit.
- **By sea**, about 20,000 km via Suez: $10 \times 20{,}000 \times 0.0161 \approx 3{,}200$ kg CO2e, or about 0.64 kg per unit.

Even though the sea route is more than twice as long, air emits about 15 times as much for this shipment. With the radiative-forcing uplift that some methods apply to capture aviation's non-CO2 warming effects at altitude, the ratio rises to about 25.

> **Key idea:** Mode choice multiplies freight emissions by one to two orders of magnitude; most other logistics improvements move them by percentages. The highest-leverage sustainability decision in many supply chains is avoiding the air-freight expedite, which usually means fixing the forecast, lead time, or safety stock that made it necessary.

This is where sustainability and the rest of the course meet. Module 08 showed that air freight pays for itself on inventory cost for high-value goods; this module adds its emissions cost. A planner who can cut the expedite rate from 5% to 1% of volume by holding a little more safety stock will often reduce both cost and emissions.

## Data quality and traceability

Most Scope 3 inventories begin with **spend-based** estimates: dollars spent in a category times an average emissions intensity for that industry. They are quick and complete, but blind to supplier choice: a cleaner supplier with the same price produces the same estimate. Better methods use **activity data** (tonnes, kilometres, kilowatt-hours, as in the transport example) and, best, **supplier-specific** data from the supplier's own measured footprint.

Traceability is the ability to follow a product and its inputs back through the supply chain: which farm, which mine, which smelter, which factory. It matters for emissions, but also for forced-labour laws, conflict minerals, deforestation rules, and product recalls. It is hard for the same reason supply-chain risk is hard: visibility usually ends at tier 1, while the problems sit at tiers 2 to 5.

## Circularity

A linear supply chain makes, uses, and discards. A circular one is designed so products and materials go back around the loop in the figure: repair, reuse, remanufacturing, and recycling, with disposal as the leak. Each step down that list recovers less of the original value: repair keeps the whole product working, while recycling keeps only the material.

Circularity is constrained by the reverse supply chain, and the arithmetic usually shows that collection is the binding step. Suppose 100,000 units are sold, 30% come back at end of life, and the returns sort into 60% remanufacturable, 30% recyclable, and 10% scrap.

| Flow | Units | Share of units sold |
|---|---|---|
| Remanufactured | 18,000 | 18% |
| Recycled | 9,000 | 9% |
| Disposed after sorting | 3,000 | 3% |
| Never collected | 70,000 | 70% |

Better sorting, raising remanufacturable returns from 60% to 70%, moves the remanufactured share only from 18% to 21%. Raising collection from 30% to 50%, through deposits, take-back schemes, or leasing instead of selling, moves it to 30%. The design of the loop's front end matters more than the efficiency of the plant at its back end.

> **Pitfall:** Treating every return as reusable. Returns arrive in uncertain condition, quantity, and timing. A remanufacturing plan needs inspection and grading capacity, a forecast of return volumes and quality, and a market for the remanufactured product, or the returns simply pile up somewhere else.

## Trade-offs

Sustainability choices interact with cost, service, and resilience. Local sourcing cuts transport emissions but may move production to a grid with higher emissions per kilowatt-hour. Reusable packaging cuts waste but adds a reverse flow, cleaning capacity, and inventory of the packaging itself. Slower, lower-emission modes lengthen the pipeline and raise safety stock. A rigorous analysis puts each option on a functional unit, includes the inventory and service consequences, and makes the value judgement explicit rather than leaving it hidden in an assumption.

## Self-test

1. A company's electricity supplier burns gas to make the power the company buys. Which scope are those emissions for the company? *(Scope 2.)*
2. Using the figure's factors, what are the emissions of moving 4 tonnes 1,500 km by long-haul heavy truck? *($4 \times 1{,}500 \times 0.105 = 630$ kg CO2e.)*
3. A product's reusable crate emits 12 kg CO2e to make and 0.4 kg per trip to wash and return; a single-use box emits 0.9 kg. After how many trips is the crate better? *(The crate's per-trip footprint is $12/n + 0.4$, which falls below 0.9 when $n > 24$: from 25 trips on.)*
4. In the circularity table, what remanufactured share would you get with 50% collection and 70% remanufacturable returns? *($0.5 \times 0.7 = 35\%$.)*
