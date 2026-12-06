# Network Flow and Capacity

Two suppliers can ship 70 units a week between them. Customers want more than that. Yet the network delivers only 60. Where are the missing 10 units, and which investment would actually get them to customers: more supplier output, more plant capacity, or a bigger warehouse lane?

Questions like this reduce to flow through a capacitated network, and they have a precise answer. In this lab you will implement the classic algorithm for the maximum flow through a network, and then read its output the way a planner should: as a map of which arcs bind and what relieving each would be worth.

![Supply network capacity map with a binding outbound lane](/courses/supply-chain-systems/network-capacity-map.svg)

## The model

The lab's network has a **source** node feeding two suppliers, two plants, a warehouse, and a **demand** node standing for all customers. Each arc carries a weekly capacity:

| Arc | Capacity | Arc | Capacity |
|---|---|---|---|
| source → supplier_a | 40 | plant_1 → warehouse | 30 |
| source → supplier_b | 30 | plant_1 → demand | 10 |
| supplier_a → plant_1 | 25 | plant_2 → warehouse | 20 |
| supplier_a → plant_2 | 20 | plant_2 → demand | 15 |
| supplier_b → plant_1 | 15 | warehouse → demand | 35 |
| supplier_b → plant_2 | 25 | | |

> **Definition:** A **flow** assigns each arc $(u, v)$ an amount $f(u, v)$ with $0 \le f(u,v) \le c(u,v)$, its capacity, such that at every node other than the source and sink, flow in equals flow out (**conservation**). The **value** of the flow is the total leaving the source. The **maximum flow** problem asks for a flow of largest value.

The source and demand nodes are modelling devices. If you have several suppliers and many customers, connect one "super source" to every supplier with an arc whose capacity is that supplier's output, and every customer to one "super sink" with an arc whose capacity is that customer's demand. The arcs out of `source` in the lab play exactly that role.

## Why greedy filling fails

The obvious algorithm is: find any path from source to sink with spare capacity on every arc, push as much as the tightest arc allows, repeat until no path is left. It can get stuck below the maximum, because an early path may use an arc in a way that blocks better routes later.

The fix is to allow later paths to *undo* part of an earlier choice. That is what the residual graph is for.

> **Definition:** Given a flow $f$, the **residual graph** has, for every arc $(u, v)$, a forward arc with residual capacity $c(u,v) - f(u,v)$ (room to send more) and a reverse arc $(v, u)$ with residual capacity $f(u,v)$ (room to cancel flow already sent). An **augmenting path** is a source-to-sink path in the residual graph whose arcs all have positive residual capacity.

Pushing $\delta$ units along an augmenting path that uses a reverse arc $(v, u)$ means sending $\delta$ fewer units from $u$ to $v$: the flow is rerouted, not reversed physically. For example, if supplier_b's 15 units were first sent to plant_1, a later path can cancel some of them via the reverse arc plant_1 → supplier_b and send them to plant_2 instead, freeing plant_1's inbound capacity for supplier_a.

## Edmonds-Karp

**Ford-Fulkerson** is the method: augment along residual paths until none remain. **Edmonds-Karp** (1972) is the specific choice of always augmenting along a *shortest* path, found by breadth-first search. That choice guarantees termination in $O(VE)$ augmentations, so $O(VE^2)$ time for $V$ nodes and $E$ arcs, regardless of the capacities. For planning networks of this size it is instantaneous, and it is transparent enough that you can trace every step.

One augmentation is:

1. Breadth-first search from the source over arcs with positive residual capacity, recording each node's parent.
2. If the sink was not reached, stop: the current flow is maximal.
3. Otherwise walk the parent pointers back from the sink and find the **bottleneck**, the smallest residual capacity on the path.
4. Subtract the bottleneck from every forward residual on the path and add it to every reverse residual.

## What to implement

The starter has three `TODO`s:

1. `bfs(residual, source, sink)` — return a dictionary mapping each reached node to its parent (the source maps to `None`), or `None` if the sink is unreachable.
2. In `max_flow`, the path bottleneck `increment`.
3. In `max_flow`, the residual update along the path: forward residuals down, reverse residuals up.

The harness prints the maximum flow and the shipments on five arcs. Submit when your output matches. Because a maximum flow is not unique, the per-arc shipments depend on the order in which BFS explores neighbours; follow the dictionary order the starter already uses and do not sort.

## Reading the answer: the minimum cut

The algorithm stops when no augmenting path exists. At that moment, let $S$ be the set of nodes still reachable from the source in the residual graph. Every arc from $S$ to the rest is saturated, and that set of arcs is a bottleneck you can name.

> **Theorem (max-flow min-cut):** For any source-sink network, the maximum flow value equals the minimum capacity of a **cut**, a set of arcs whose removal disconnects the sink from the source. Ford and Fulkerson proved it in the mid-1950s. The problem had been posed to them by T. E. Harris, who with F. S. Ross had studied the capacity of the Soviet and Eastern European rail network; as Alexander Schrijver's history notes, their interest was in the minimum cut, the cheapest way to interdict it.

> **Derivation (why any cut bounds any flow):** Take a cut separating node set $S$ (containing the source) from $T$ (containing the sink). By conservation, the flow's value equals the flow on arcs from $S$ to $T$ minus the flow on arcs from $T$ back to $S$. The first term is at most the cut's capacity and the second is at least zero, so every flow is at most every cut. When the algorithm stops, arcs from the reachable set $S$ are all saturated and arcs into $S$ all carry zero flow (otherwise a reverse residual would extend $S$), so the flow equals that cut's capacity. A flow equal to a cut must be maximal.

In this network the algorithm stops with every node except `demand` reachable. The minimum cut is the three arcs into demand: $10 + 15 + 35 = 60$. Upstream there is slack: supplier_b ships only 20 of its 30, and plant_2 sends only 5 of its 20 to the warehouse.

> **Key idea:** The min cut is the investment map. Adding supplier or plant capacity here buys nothing, because neither crosses the cut. Each unit of extra capacity on the warehouse → demand lane, or on either plant's direct lane, adds a unit of delivered flow until some other cut becomes binding. Capacity spent anywhere else is wasted.

## Self-test

1. In the lab network, raise warehouse → demand from 35 to 40. What is the new maximum flow? And if you raise it to 50? *(At 40 the cut into demand is 10 + 15 + 40 = 65, still below the source's 70, and the upstream slack can route it: 65. At 50 the cut into demand is 75, so the source's 70 binds instead; the plants can send out 40 + 35 = 75, so 70 is achievable. Past 45, extra warehouse lane capacity is wasted.)*
2. Why does Edmonds-Karp need the reverse residual arcs? *(Without them an early path can block better routes and the search stops below the maximum.)*
3. A cut has capacity 55 and someone claims a flow of 58. What do you conclude? *(The claim is wrong: no flow can exceed any cut.)*
