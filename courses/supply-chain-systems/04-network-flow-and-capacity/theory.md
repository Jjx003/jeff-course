# Flow Networks

A flow network has directed arcs with capacities. The question is how much material can move from a source to a sink without exceeding any arc capacity.

For each arc $(u,v)$:

$$
0 \le f(u,v) \le c(u,v)
$$

At every intermediate node, flow conservation holds:

$$
\sum_i f(i,v) = \sum_j f(v,j)
$$

## Residual capacity

If an arc has capacity 20 and current flow 13, it has 7 units of forward residual capacity. The residual graph also includes reverse capacity, allowing an algorithm to undo earlier choices.

## Edmonds-Karp

Edmonds-Karp repeatedly finds the shortest augmenting path in the residual graph using breadth-first search. It augments by the smallest residual capacity on that path. The algorithm is not the fastest max-flow method, but it is transparent and good for small planning models.

## Modelling tricks

Real networks rarely arrive in source-sink form. Three standard transformations get them there.

- **Many suppliers and customers.** Add a super source with an arc to each supplier (capacity = its output) and a super sink with an arc from each customer (capacity = its demand). The lab's `source` and `demand` nodes are exactly this.
- **Node capacities.** A warehouse that can handle 50 units a week, whatever lanes feed it, is a capacity on a node, not an arc. Split the node into an "in" node and an "out" node joined by one arc of capacity 50; all inbound arcs go to the in node and all outbound arcs leave the out node.
- **Undirected lanes.** A two-way lane of capacity $c$ becomes two directed arcs, each of capacity $c$.

## Why shortest paths

Plain Ford-Fulkerson with arbitrary path choice can take a number of augmentations proportional to the capacities themselves, and with irrational capacities it may not even terminate. Edmonds and Karp (1972) showed that augmenting along a shortest path (fewest arcs) prevents this: the BFS distance from the source to any node never decreases, and each arc can be the bottleneck of an augmentation only $O(V)$ times before its endpoint's distance must grow. That bounds the number of augmentations by $O(VE)$, each costing one $O(E)$ BFS, for $O(VE^2)$ overall. Faster algorithms exist (push-relabel, and recent near-linear-time methods), but for planning models of a few thousand arcs the difference rarely matters.

## Beyond maximum flow

Maximum flow answers "how much can get through". Planners usually also ask "at what cost", which is the **minimum-cost flow** problem: each arc has a cost per unit as well as a capacity, and you ship a required amount at least total cost. Transportation problems, assignment problems, and many network-design subproblems are special cases, and linear-programming solvers handle them directly. A useful habit is to solve the max-flow version first: if the required volume exceeds the max flow, no cost optimisation will help, and the min cut tells you which capacity to buy.

## Supply-chain interpretation

The final max flow is not just a number. The binding arcs explain what investment or recovery action matters. If warehouse outbound capacity binds, adding supplier output will not improve customer fill until the warehouse lane is fixed.
