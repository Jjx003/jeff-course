## When an equation looks dense

1. Write the shape of every array and name each axis in words.
2. Find the indices that are not summed. They give the output shape.
3. Turn those indices into outer loops and each summed index into an inner loop.
4. Compute one entry by hand with small numbers.
5. Replace the loops with array code and check that the entry matches.

## Quick translations

| Math | Read it as | Array code |
|---|---|---|
| $X_{ij}$ | row $i$, column $j$ | `X[i, j]`, counting from 0 |
| $\sum_i X_{ij}$ | add over rows | `X.sum(axis=0)` |
| $XW$ | sum over the shared index | `X @ W` |
| $A \odot B$ | multiply matching entries | `A * B` |
| $X^\top$ | swap rows and columns | `X.T` |
| $\mathbb{E}_{i \sim p}[s_i]$ | average weighted by $p$ | `(p * s).sum()` |
| $\nabla_w L$ | one slope per entry of $w$ | an array shaped like `w` |

## Common mistakes

- **Trusting shapes alone.** With a square matrix, `X @ w` and `X.T @ w` both run but usually give different answers. Check one entry by hand.
- **Mixing up sum and mean.** A missing $\frac{1}{N}$ makes both the loss and its gradient $N$ times larger.
- **Assuming letters have fixed meanings.** Another paper may use $i$ for features or store examples as columns. Look for the definitions first.
