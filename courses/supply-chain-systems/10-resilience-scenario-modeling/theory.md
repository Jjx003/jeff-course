# Scenario Models

A scenario model combines probability, impact, recovery time, and mitigation cost.

Expected annual loss can be approximated as:

$$
E[L] = p \times impact
$$

where impact may include lost margin, expediting, penalties, scrap, overtime, and customer churn.

## Recovery metrics

Two useful measures are:

- time to survive: how long the system can continue before customer impact
- time to recover: how long until normal service is restored

If time to survive is shorter than time to recover, the gap creates customer impact unless another mitigation is available.

## Mitigation value

A mitigation has value if it reduces expected loss by more than its annual cost, while also fitting strategy and feasibility constraints.

Not all risk reduction is visible in expected value. A low-probability, high-severity event may be worth mitigating because it threatens the enterprise, not because the simple expected value is large.

## Computing TTS for a network

For a single node with only inventory behind it, TTS is just days of cover: stock divided by daily demand. For a real network it is the answer to an optimisation problem. In the approach Simchi-Levi and colleagues describe, you remove one node, then ask a linear program how long the remaining network (its inventories, spare capacity at other plants, alternate suppliers and routes, each with its own ramp time) can keep meeting demand. Repeat for every node. Comparing each node's TTS with its TTR flags the nodes whose loss would reach customers.

The same model also yields a **performance impact**: the lost sales or margin if the node is down for its TTR. In their work with Ford, the authors found that the nodes with the largest performance impact were often not the ones with the largest spend. Low-cost, single-sourced parts with long recovery times rank high, which is the bottleneck-item warning from module 06 expressed in days rather than dollars.

## Expected value versus tail risk

Expected loss ranks risks by their mean. Two refinements matter in practice.

- **Tail measures.** The value at risk at 95% is the loss exceeded in only 5% of years; the conditional value at risk (CVaR) is the average loss in that worst 5%. These describe what a bad year looks like, which is what lenders, boards, and regulators ask about.
- **Correlation across scenarios.** Expected losses add even when scenarios are correlated, but tails do not. A regional earthquake can close a port, cut power, and halt a supplier together. Scenario models that treat those as independent understate the worst year badly; build compound scenarios explicitly.

## Stress tests

In 2020 David Simchi-Levi and Edith Simchi-Levi argued that critical supply chains should be stress-tested the way banks have been since 2008: build a digital model of the network, remove nodes one at a time and in plausible combinations, and report TTS, TTR, and performance impact. The point is not prediction. It is to find, before an event, the nodes where any disruption would reach customers, so that buffers, alternates, and recovery plans are put where they matter.
