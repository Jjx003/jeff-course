# Tips

- Start every case by drawing nodes and arcs before discussing solutions. Label each arc with capacity and lead time, and each node with the buffers it holds.
- Price couplings, not quotes. For any sourcing or routing change, fill in a landed-cost table: price, freight, pipeline holding ($d \times L$), safety-stock holding ($z\sigma\sqrt{L}$), and disruption exposure.
- Use Little's law as a sanity check everywhere: inventory = throughput x time. If a warehouse claims 3 days of dwell time at 500 pallets a day but holds 4,000 pallets, one of the numbers is wrong.
- Ask which signal each decision-maker trusts: forecast, incoming orders, point-of-sale demand, or production schedule. Decisions made on a distorted or delayed signal oscillate.
- Find the decoupling point. Upstream of it you manage forecast error; downstream you manage customer waiting time. Many design debates are really arguments about where it should sit.
- If two teams optimise different metrics, expect coordination losses, and look for them where the metrics meet (price versus inventory, utilisation versus warehouse space, sales volume versus order volatility).
- Remember the square root: independent weekly variability grows with $\sqrt{L}$, but pipeline stock grows with $L$. Long lead times are expensive mainly through the pipeline, and dangerous mainly through disruption exposure.
