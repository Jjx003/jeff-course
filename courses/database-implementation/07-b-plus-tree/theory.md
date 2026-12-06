# Theory: B+ Tree Index

## Why B+ Trees?

Disk access is expensive: a random 4 KB page read costs tens of microseconds on an NVMe SSD and around 10 ms on a spinning disk. Searching an unindexed table of $N$ rows requires reading all $N/\text{rows\_per\_page}$ pages. For $N = 10^8$ rows and 100 rows/page, that is $10^6$ pages, or 4 GB: about 20 seconds of sequential reading at 200 MB/s on an HDD, to find one row.

A B+ tree keeps the height small. Suppose each node is a 4 KB page that holds about 200 keys, so an internal node has up to $f = 200$ children (its **fan-out**) and a leaf holds up to 200 entries. How many keys fit in a tree of height $h$, where height counts the levels from root to leaf?

> **Derivation (capacity of a tree of height $h$):** The root has up to $f$ children. Each of them has up to $f$ children, so level 2 has up to $f^2$ nodes, and the leaf level, level $h$, has up to $f^{h-1}$ leaves. Each leaf holds up to $f$ entries, so the tree holds up to $f^{h-1} \cdot f = f^h$ keys.
>
> With $f = 200$: $h = 3$ gives $200^3 = 8 \times 10^6$ keys and $h = 4$ gives $200^4 = 1.6 \times 10^9$ keys. Every node except the root is at least half full, so even in the worst case each level below the root multiplies by at least 100. The root needs only 2 children, so $h = 4$ still holds at least $2 \cdot 100 \cdot 100$ leaves of 100 entries each: $2 \times 10^6$ keys.

**Key idea:** A lookup reads one node per level, so it costs $h$ page reads, and $h$ grows with the logarithm of $N$ to the base of the fan-out. With $f = 200$, $h = 4$ covers a billion keys; in practice the top one or two levels stay in the buffer pool, so a lookup often costs one or two actual disk reads.

---

## B vs. B+ Tree

**B tree**: stores key-value pairs in **both** internal and leaf nodes.
- Advantage: sometimes find the value without reaching a leaf.
- Disadvantage: internal nodes are larger (keys + values), reducing branching factor. A range scan has to walk up and down the tree in order, because there is no chain of leaves to follow.

**B+ tree**: stores values **only** in leaf nodes; internal nodes store separator keys only.
- Internal nodes can hold more keys → higher branching factor → shorter tree.
- Leaves are linked in a sorted linked list → range scans are a single O(range\_size) leaf traversal after finding the start.

The mainstream relational systems (PostgreSQL, MySQL InnoDB, SQL Server, SQLite) use B+ tree variants for their ordinary indexes, and InnoDB stores each table itself as a B+ tree keyed on the primary key. Filesystems use them too: XFS keeps its metadata in B+ trees, and Btrfs is named after the B-tree it is built on.

---

## Invariants

For a B+ tree of order $d$ (max $2d$ keys per node):

| Node type | Min keys | Max keys | Min children | Max children |
|-----------|----------|----------|--------------|--------------|
| Leaf (non-root) | $d$ | $2d$ | — | — |
| Internal (non-root) | $d$ | $2d$ | $d+1$ | $2d+1$ |
| Root | 1 | $2d$ | 2 | $2d+1$ |

A note on terminology: the table above uses the textbook parameter $d$, where a node holds up to $2d$ keys. The code in this module instead uses a constant `ORDER` that denotes the **maximum fan-out** (maximum number of children), which is the more common convention in real implementations. With that convention a node holds up to `ORDER - 1` keys. So for `ORDER = 4` as used in this module, max keys per node = `ORDER - 1 = 3`, max children = `ORDER = 4`, and overflow triggers when a node reaches `ORDER = 4` keys. For an internal node that is the moment it has `ORDER + 1 = 5` children; holding exactly `ORDER` children is legal. (The two parameterizations describe the same family of trees; they are not equal — `ORDER` is a fan-out, $d$ is a half-capacity.)

---

## Leaf Split

Let $m$ be the number of keys in the node that just overflowed; in this module $m = $ `ORDER` $= 4$ for both kinds of node. When a leaf has $m$ keys $k_0 < k_1 < \dots < k_{m-1}$ after an insert, split it at $\lfloor m/2 \rfloor = 2$:

$$[\underbrace{k_0 \dots k_{\lfloor m/2 \rfloor - 1}}_{\text{left}}\ |\ \underbrace{k_{\lfloor m/2 \rfloor} \dots k_{m-1}}_{\text{right}}]$$

The first key of the right leaf, $k_{\lfloor m/2 \rfloor}$, is **copied** up to the parent as a separator. The key remains in the right leaf (so range scans work correctly).

---

## Internal Node Split

When an internal node has $m = $ `ORDER` $= 4$ keys, and so `ORDER + 1 = 5` children, after inserting a child pointer, let $p = \lfloor (m-1)/2 \rfloor = 1$ (the lab's `mid`):

$$[\underbrace{k_0 \dots k_{p-1}}_{\text{left}}\ |\ \underbrace{k_{p}}_{\text{promoted}}\ |\ \underbrace{k_{p+1} \dots k_{m-1}}_{\text{right}}]$$

The key $k_p$ is **moved** (not copied) to the parent. The left node keeps children $0$ to $p$, the right node gets children $p+1$ to $m$. This is the critical difference from leaf splits. In the lab's last insert the root holds keys 3, 5, 7, 9, so $k_1 = 5$ moves up, the left node keeps 3, and the right node gets 7 and 9; the figure on the task page shows the tree before and after.

**Pitfall:** Splitting an internal node with the leaf rule (keep $k_p$ in the right node as well as promoting it) leaves a separator with no matching boundary: the right node then has as many keys as children, and the child-index arithmetic in search goes off by one.

---

## Search

Traverse from root to leaf following separator keys:

```
At internal node with keys [k1, k2, ..., km]:
  if query < k1:   go to children[0]
  if k1 <= query < k2: go to children[1]
  ...
  if query >= km:  go to children[m]
```

At the leaf, scan linearly for the exact key. Linear scan is fast because leaf data is already in cache after the page load.
