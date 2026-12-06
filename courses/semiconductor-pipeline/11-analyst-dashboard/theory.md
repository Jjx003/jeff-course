# Theory: Ranking Bottlenecks

A bottleneck ranking is a compact model. It is useful because it forces assumptions into the open.

## Utilization

Utilization compares demand with effective capacity:

$$
\text{utilization} = \frac{\text{demand}}{\text{capacity}}
$$

Values above 1.0 mean demand exceeds current capacity.

**Pitfall:** Using nameplate capacity. In real semiconductor work, "capacity" should already include yield, uptime, product mix, and qualification constraints, or every utilization figure is flattered.

## Backlog clearance

Backlog clearance estimates how long a queue would take to clear at the current monthly rate:

$$
\text{months to clear} = \frac{\text{backlog}}{\text{monthly clear rate}}
$$

This is a rough queueing proxy. It ignores new incoming orders, but it is still helpful for comparing layers.

## Constraint score

The score in this exercise combines three ideas:

$$
\text{score} =
0.55u + 0.30b + 0.15s
$$

where:

- $u$ is utilization.
- $b$ is months to clear backlog.
- $s$ is strategic weight.

Score the HBM row by hand before opening the box: demand 132 against capacity 90, a backlog of 210 cleared at 42 per month, strategic weight 4.8.

> **Derivation (the HBM score):** $u = 132 / 90 = 1.467$ and $b = 210 / 42 = 5.00$ months. Then $0.55 \times 1.467 = 0.807$, $0.30 \times 5.00 = 1.500$, and $0.15 \times 4.8 = 0.720$, which sum to $3.027$, printed as 3.03. Notice that backlog contributes the most even though its weight is smaller than utilization's.

**Pitfall:** Reading the weights as importance. The inputs live on different scales (in this dataset utilization runs 1.07 to 1.47, backlog 2 to 5 months, strategic weight 3.9 to 5.0), so a weight only means something together with the spread of its input. The weights are not universal either. In real work, you would test sensitivity: does the ranking change if backlog matters more, or if strategic weight is lower?

## Why qualitative notes stay in the output

Dashboards can create false precision. A score of 3.03 is not magic. The note reminds the analyst why the row matters: HBM allocation, advanced packaging, optics, power, cooling, mature-node exposure, or policy sensitivity. Good analysis keeps numbers and narrative tied together.
