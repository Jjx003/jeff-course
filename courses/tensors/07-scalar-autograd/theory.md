# Theory: Scalar Autograd and Computation Graphs

## What is Autograd?

In the previous problem you derived gradients by hand and wrote them out
explicitly as matrix formulas. That works for a single fixed architecture,
but neural networks can have arbitrary structure — and rewriting gradients
by hand for every new model is impractical.

**Automatic differentiation** (autograd) solves this by recording what
operations were performed during the forward pass and then replaying them
in reverse to compute gradients.

---

## Computation Graphs

When you write `L = (a * b + c) ** 2`, you are implicitly constructing a
**directed acyclic graph** (DAG):

![Six boxes joined by arrows. a = 2 (grad -24) and b = -3 (grad 16) feed t1 = a*b = -6 (grad 8). t1 and c = 10 (grad 8) feed t2 = t1+c = 4 (grad 8), which feeds L = t2^2 = 16 (grad 1). The top line of each box is its forward value; the second line is the gradient of L with respect to that node.](/courses/tensors/07-autograd-graph.svg)

Each node stores:
- Its **output value** (computed during the forward pass).
- A **`_backward` closure** that knows how to propagate gradients back to
  its inputs.
- References to its **parent nodes** (`_prev`).

---

## The Chain Rule, Mechanised

Backpropagation is just the chain rule applied systematically:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial x}$$

For each operation $z = f(x, y)$, the `_backward` closure:
1. Reads the incoming gradient $\frac{\partial L}{\partial z}$ from `out.grad`.
2. Multiplies it by the **local** partial derivative $\frac{\partial z}{\partial x}$.
3. **Accumulates** the result into `x.grad` (using `+=`, not `=`, because a
   variable can appear in multiple places in the graph).

---

## Operation-by-Operation Backward Rules

| Operation | Forward | Backward |
|-----------|---------|----------|
| $z = x + y$ | $z = x + y$ | $\dot x \mathrel{+}= \dot z$, $\dot y \mathrel{+}= \dot z$ |
| $z = x \cdot y$ | $z = xy$ | $\dot x \mathrel{+}= y \cdot \dot z$, $\dot y \mathrel{+}= x \cdot \dot z$ |
| $z = x^n$ | $z = x^n$ | $\dot x \mathrel{+}= n x^{n-1} \cdot \dot z$ |
| $z = \text{ReLU}(x)$ | $z = \max(0,x)$ | $\dot x \mathrel{+}= \mathbf{1}[z>0] \cdot \dot z$ |

(Dot notation: $\dot z \equiv \frac{\partial L}{\partial z}$, the gradient
stored in `z.grad`. This is shorthand for this page only, not a time derivative.)

Check the table against the figure by running the backward pass by hand.

> **Derivation (backward pass for $L = (ab + c)^2$):** Start with
> $\dot L = 1$.
>
> - pow: $L = t_2^2$, so $\dot t_2 = 2 t_2 \cdot \dot L = 2 \cdot 4 \cdot 1 = 8$.
> - add: $t_2 = t_1 + c$ passes the gradient through unchanged:
>   $\dot t_1 = 8$ and $\dot c = 8$.
> - mul: $t_1 = ab$ sends each input the *other* input times the incoming
>   gradient: $\dot a = b \cdot \dot t_1 = -3 \cdot 8 = -24$ and
>   $\dot b = a \cdot \dot t_1 = 2 \cdot 8 = 16$.
>
> These are the values the lab prints. Each step used only its own local rule
> and the gradient handed to it, which is exactly what a `_backward` closure does.

> **Key idea:** Every operation only needs to know its own local derivative.
> The chain rule across the whole graph is assembled automatically by visiting
> the nodes in reverse topological order and accumulating into `.grad`.

---

## Topological Order

To apply the chain rule correctly, gradients must flow from **output toward
inputs** — i.e., a node must receive all incoming gradients before calling
`_backward`. Topological sort guarantees this: we process each node only
after all nodes that depend on it have already been processed.

A standard recursive DFS post-order traversal gives topological order:

```python
def build_topo(node):
    if node not in visited:
        visited.add(node)
        for parent in node._prev:
            build_topo(parent)
        topo.append(node)  # append AFTER recursing into parents
```

After building `topo`, iterate it in **reverse** to go from output to inputs.

---

## Why `+=` Not `=`

A variable can feed into multiple downstream nodes. For example if `a` is
used twice:

```python
L = a * a
```

The graph has two edges from `a` to the `mul` node. During backprop, `a.grad`
receives a contribution from each edge. Using `+=` ensures both contributions
are summed — this is the **multi-variate chain rule**.

---

## From Scalar to Tensor Autograd

This scalar engine is the exact conceptual foundation of PyTorch's autograd.
The only difference in practice is that PyTorch operates on tensors (arrays)
instead of scalars, and the local gradients become Jacobians or efficient
Jacobian-vector products. The graph structure and the `+=` accumulation rule
are identical.
