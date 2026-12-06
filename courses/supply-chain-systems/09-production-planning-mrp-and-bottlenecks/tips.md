# Tips

- Explode demand through the bill of materials before discussing component orders. If a component's demand is being forecast independently of its parent's plan, ask why.
- Fill in an MRP record row by row: gross requirements, scheduled receipts, projected available, net requirements, planned receipts, then offset by lead time to get releases.
- Check finite capacity after material feasibility. A material plan that needs more machine hours than exist is not a plan.
- Find the bottleneck before improving anything. Capacity added elsewhere only builds inventory.
- Protect the bottleneck from starvation, rework, and unnecessary changeovers. Inspect before it, not after it, so it never spends time on parts that will be scrapped.
- Size batches at the bottleneck by the hours its setups consume, not by local setup cost. At non-bottlenecks, small batches are almost free.
- Use the EOQ's flatness: a rough $Q^*$ is close enough, and rounding to a convenient pack or truck size costs little.
- Use Little's law to read a plant: WIP / throughput = flow time. Rising WIP at constant output means lengthening lead times.
- Do not chase 100% utilisation on every resource. Queues grow like $u/(1-u)$.
