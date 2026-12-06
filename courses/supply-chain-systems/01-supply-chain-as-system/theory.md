# A Supply Chain Is a Feedback System

The naive picture is linear:

```mermaid
flowchart LR
  S[Supplier] --> F[Factory] --> W[Warehouse] --> R[Retailer] --> C[Customer]
```

Real supply chains are feedback systems. Demand signals travel upstream, capacity and inventory decisions travel across time, and disruptions can create second-order effects far away from the original event.

## Four flows

Every rigorous supply-chain model separates at least four flows.

| Flow | What moves | Common failure mode |
|---|---|---|
| Physical | parts, products, containers, returns | late, damaged, blocked, misallocated |
| Information | forecasts, orders, inventory records, status | delayed, distorted, stale, incompatible |
| Financial | payments, credit, working capital, penalties | cash tied in inventory, supplier distress |
| Risk | exposure to shortages, quality, policy, weather, labor | hidden concentration or correlated failure |

The physical flow cannot be fixed by transportation alone if the information flow is poor. A perfect forecast cannot help if the supplier contract has no flexibility. A resilient sourcing plan can still fail if working capital is exhausted before recovery.

## State variables

A useful model tracks state variables instead of only events:

- on-hand inventory
- on-order inventory
- backlog
- available capacity
- supplier commitments
- transportation slots
- cash tied in inventory

The state at time $t$ determines what decisions are feasible at time $t+1$.

## Buffers and decoupling

Buffers absorb variability. Inventory is the visible buffer, but not the only one. Capacity slack, lead-time slack, supplier options, alternate routings, and cash reserves are also buffers.

A decoupling point is where the system switches from forecast-driven to order-driven behavior. A make-to-stock snack brand decouples at finished goods inventory. A custom industrial equipment maker may decouple at raw materials or even engineering capacity.

## Local objectives can damage the system

A purchasing team rewarded only for unit price may choose a distant low-cost supplier, raising lead time, pipeline inventory, minimum order quantities, and disruption exposure. A factory rewarded only for utilization may run large batches that overload warehouses and hide demand changes.

The course repeatedly asks:

1. What is the system objective?
2. Which constraint is binding?
3. Which uncertainty matters?
4. Which local incentive could make the global outcome worse?

## Feedback with delay oscillates

Why insist on "feedback system" rather than "pipeline"? Because a decision that reacts to a delayed signal tends to overshoot. Jay Forrester's industrial dynamics work at MIT (first published in Harvard Business Review in 1958, then the 1961 book *Industrial Dynamics*) simulated production-distribution chains and showed that a modest, permanent change in retail sales could produce much larger swings in factory output, purely from ordering delays and inventory-correction rules. No stage was irrational; each corrected its own inventory gap with the information it had.

The mechanism is easy to see in a single stage. Suppose you correct an inventory gap by ordering the whole gap each week, but orders take three weeks to arrive. For three weeks you keep seeing the same gap and keep ordering for it, so you order the correction three times. When the deliveries land you have too much, and the cycle reverses. The cure is to decide on **inventory position** (on-hand plus on-order minus backlog), which already counts what is in the pipeline, rather than on on-hand stock alone. Module 05 drills that bookkeeping, and module 07 measures how far the overshoot grows across several stages.

> **Key idea:** The delay between a decision and its effect, not the size of the shock, is what makes supply chains oscillate. Shortening lead times and making every decision on inventory position remove most of the overshoot before any forecasting improvement is needed.

## Total cost, written out

The landed-cost comparison in the main article generalises to a total-cost expression you can apply to any sourcing or network decision. Per unit, with annual demand $D$, unit price $c$, freight $f$, holding rate $r$, lead time $L$ (in weeks, with weekly demand $d = D/52$), weekly standard deviation $\sigma$, and service factor $z$:

$$
\text{landed cost} = c + f + \frac{r\,c\,\big(dL + z\sigma\sqrt{L}\big)}{D} + \frac{\text{expected disruption loss}}{D}.
$$

The third term grows linearly with lead time through pipeline stock and with its square root through safety stock. The fourth term is the one module 10 estimates, and for long, concentrated lanes it is often the largest. A decision that changes only $c$ is rare; a decision analysed as if it did is common.

## State variables, revisited

The list of state variables above is not bookkeeping for its own sake. Each one is a different buffer, and the system's resilience is the sum of them. Two firms with the same inventory can have very different exposure if one also has spare capacity, qualified alternates, and a cash reserve. When you model a supply chain, carry all of the states forward in time: a policy that looks safe on inventory alone can be infeasible because it exhausts cash or capacity first.
