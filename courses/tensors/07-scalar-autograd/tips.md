# Tips & Notes

## Start with `__add__` and `__mul__`

These two operations are the core. Get them right first — the others follow
the same pattern. Once `backward()` works for `a * b + c`, you can add
`__pow__` and `relu` one at a time.

## The `+=` Rule Is Non-Negotiable

Always accumulate gradients with `+=`, never `=`. If a value is used in
multiple places in the expression (e.g., `a * a`), both uses must add their
gradient contribution. Overwriting with `=` silently drops one of them.

## Wrap Plain Numbers Early

Add this to every binary operation:

```python
other = other if isinstance(other, Value) else Value(other)
```

Without it, `a * 2.0` will crash. With it, expressions like `a * 2.0 + 1.0`
work seamlessly.

## Check Topological Order Visually

For `L = (a * b + c) ** 2`, one valid topo order (before reversal) is:

```
a, b, (a*b), c, (a*b+c), L
```

Reversed: `L, (a*b+c), (a*b), c, b, a`. Because `_prev` is a `set`, your
traversal may visit siblings in a different order (for example `b` before `a`,
or `c` before `a*b`). Any order is correct as long as every node comes after
all of its inputs. Printing each node as you call `_backward()` helps confirm
that.

## Implement Convenience Wrappers Last

`__neg__`, `__sub__`, `__truediv__`, `__radd__`, `__rmul__` are all one-liners
once the primitives work. For example:

```python
def __neg__(self):   return self * -1
def __sub__(self, other): return self + (-other)
def __truediv__(self, other): return self * other**-1
```

## Numerical Gradient Check

The central-difference formula gives a reliable sanity check:

$$\frac{\partial L}{\partial x} \approx \frac{L(x+h) - L(x-h)}{2h}, \quad h = 10^{-5}$$

If your analytic gradient matches to within `1e-5`, the backward pass is
correct. If the error is large, the most common culprits are:

- Forgetting `+=` (using `=` instead).
- Wrong sign in a backward rule.
- Reading the wrong variable inside a closure (see below).

## How Closures See Variables

A Python closure looks a variable up **when it runs**, not when it is created.
That is exactly what `_backward` needs for `out.grad`: the closure is defined in
the forward pass, but `out.grad` only gets its value later, during backward.

The same rule can bite when a closure is created inside a loop:

```python
fns = []
for k in range(3):
    fns.append(lambda: k)
print([f() for f in fns])        # [2, 2, 2], not [0, 1, 2]
```

All three lambdas share the one variable `k`, which is 2 by the time they run.
Inside `__pow__` this cannot happen, because `exp` is a parameter of that one
call and every call gets its own `exp`. If you ever build closures in a loop,
bind the current value explicitly: `lambda k=k: k`.

## Next Steps

After this problem you will extend the same idea to tensors, replacing
scalar `.data` with NumPy arrays and scalar gradients with arrays of the
same shape.
