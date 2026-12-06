# Tips

- Build both forward and reverse residual edges before the first search. The starter's `max_flow` already does this; your BFS just has to respect positive residual capacity.
- In BFS, record each node's parent the moment you first see it, and return as soon as the sink is reached. Mark nodes as seen when you enqueue them, not when you dequeue them, or a node can be queued twice.
- The bottleneck on a path is the minimum residual capacity along it. Walk back from the sink with the parent map to find it, then walk back again to apply it.
- After augmenting, decrease each forward residual and increase the matching reverse residual by the same amount. Forgetting the reverse update is a bug the grader cannot see: on this lab's network it still prints the expected output. To test for it, add these arcs in this order and check you get 2, not 1: source→b (1), source→d (2), b→a (3), b→c (1), d→a (1), a→demand (1), c→demand (2). BFS first sends b's unit through a; the second unit from d can only reach demand if a later path cancels b→a through the reverse arc and reroutes b's unit through c.
- Do not sort neighbours. A maximum flow is not unique, and the expected per-arc shipments assume the starter's dictionary order.
- After it works, find the min cut yourself: the nodes reachable from `source` in the final residual graph. Every arc leaving that set should be saturated, and their capacities should add to the max flow.
