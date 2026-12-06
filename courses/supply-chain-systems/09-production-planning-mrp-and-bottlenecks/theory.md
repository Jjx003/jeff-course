# MRP Logic

Material requirements planning starts with a master production schedule and explodes it through the bill of materials.

For each component:

1. compute gross requirements
2. subtract projected available inventory
3. account for scheduled receipts
4. create planned order receipts
5. offset by lead time to create planned order releases

## Dependent demand

Component demand is dependent on parent production. If each finished unit uses 4 fasteners and the plan builds 1,000 units, gross fastener demand is 4,000 units before scrap, safety stock, and timing adjustments.

## Infinite versus finite capacity

Classic MRP can produce a material plan that assumes capacity exists. Finite-capacity planning asks whether machines, labor, tooling, and changeover windows can actually execute the plan.

## Bottleneck management

A bottleneck is the resource that constrains system throughput. Improving a non-bottleneck may improve local utilization while leaving total output unchanged.

The theory of constraints focuses attention on:

- identify the constraint
- exploit the constraint
- subordinate other decisions to the constraint
- elevate the constraint
- repeat when the constraint moves

## Changeovers and batch size

Large batches reduce changeover losses but increase inventory and delay. Small batches improve responsiveness but can starve capacity if setup times are large. The right batch size depends on the bottleneck, not only the local work center.

## Why high utilisation means long queues

Planners are often asked to run every machine at close to 100% utilisation. Queueing theory explains why that destroys lead times. For a single work centre with random arrivals and random processing times, Kingman's approximation gives the average time a job waits in the queue:

$$
W_q \approx \left(\frac{c_a^2 + c_s^2}{2}\right)\left(\frac{u}{1 - u}\right) t_e,
$$

where $u$ is utilisation (the fraction of time busy), $t_e$ the mean processing time, and $c_a$ and $c_s$ the coefficients of variation of the times between arrivals and of the processing times. It is often called the VUT equation: Variability times Utilisation times Time.

> **Derivation (the utilisation term, in numbers):** Take $t_e = 1$ hour and $c_a = c_s = 1$, typical of an unscheduled job shop, so the variability factor is 1. Then $W_q \approx u/(1-u)$ hours: 4 hours at 80% utilisation, 9 hours at 90%, 19 hours at 95%, and 99 hours at 99%. Going from 90% to 99% utilisation multiplies the wait by 11.

The utilisation term explodes as $u \to 1$; the variability term scales it. Two lessons follow. A bottleneck should be busy, but its feed should be made as regular as possible (smaller $c_a$), because there the waiting cost is unavoidable. A non-bottleneck should have slack, and that slack is not waste: it is what keeps queues short.

## Producing while consuming

The EOQ assumes a whole batch arrives at once. When a machine produces at rate $P$ while demand consumes at rate $d < P$, inventory builds only at rate $P - d$ during a run, so the peak is $Q(1 - d/P)$ rather than $Q$. The **economic production quantity** replaces $h$ with $h(1 - d/P)$:

$$
Q^*_{EPQ} = \sqrt{\frac{2DS}{h\,(1 - d/P)}}.
$$

When production is much faster than demand, this is close to the EOQ; when the two are close, batches can be much larger because little inventory accumulates.

## MRP nervousness and lot sizing

Lot-for-lot ordering in MRP passes every change in the master schedule straight down the bill of materials. A small change at the top can reschedule hundreds of component orders, a problem known as **MRP nervousness**. Common remedies are a **frozen zone** (no MPS changes inside the cumulative lead time), larger fixed lot sizes or period-order quantities (order enough to cover several periods, which is EOQ logic expressed in periods), and safety stock or safety lead time on uncertain components. Each trades some inventory for stability, and the trade is worth making where reschedules are expensive.

## MRP II and beyond

MRP grew into manufacturing resource planning (MRP II), which added capacity requirements planning and financial integration, and then into the enterprise resource planning (ERP) systems most firms run today. The underlying logic of the record in the main article is unchanged. What modern planning adds is finite-capacity scheduling, often by constraint-based or optimisation solvers, so that the material plan and the capacity plan are feasible together.
