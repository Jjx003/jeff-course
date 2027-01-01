# Debugging Guide

Work from the loss backwards. The first wrong gradient you meet is usually the cause of the ones after it: if `W2` and `b2` pass but `W1` and `b1` fail, look at `dh1`, the ReLU mask, or `dW1`.

**An exception about shapes.** Print `.shape` for both operands and name each axis. For a weight gradient, `N` must be the inner dimension so the examples are summed.

**Read the size of the relative error.** With the $|a-b|/(|a|+|b|)$ formula, common bugs leave fingerprints:

| Largest error | Likely cause |
|---|---|
| exactly 1 | wrong sign somewhere, or zero where there should be a value (or the reverse) |
| about 0.88 on every entry | a factor of `N = 16`, since $(16-1)/(16+1) \approx 0.88$: `1/N` missing or applied twice |
| about 0.33 on every entry | a factor of 2, often a missing 2 in `2 * step` |
| `1e-3` or so everywhere | float32, or a poor choice of `h` |
| `1e-9` or so | working correctly |

The actual errors are printed to stderr. The graded report shows only True or False.

**Gradients pass but the loss does not fall.** Check the update: it should be `param -= lr * grad`. Then check the learning rate.

**Finite differences agree but autograd does not.** Your backward matches your forward, so look for a difference between the two *models*. Is the loss a mean, as `F.cross_entropy` uses by default? Did you transpose weights? `nn.Linear` stores `(H, D)` where our `W1` is `(D, H)`. The starter handles that transpose for you.

**Errors get worse through a parameter.** Check that `numerical_gradient` restores the original value after each entry.

**`nan` appears.** Use the supplied `log_softmax` for the loss instead of `np.log` of a probability.

# Why Relative Error

A difference of 0.001 is negligible between gradients near 10,000 and a serious error between gradients near 0.0001. Dividing by the size of the numbers puts both on the same scale.

# What to Say in the Room

Talk through shapes as you write: "`h1` is N by H, `dz2` is N by C, I need H by C, so transpose `h1` and sum over N."

Then offer a test before you are asked:

> "I'd compare with central finite differences in float64 to check that backward matches my forward. Then I'd compare with autograd to catch differences such as sum versus mean or weight layout. Finite differences need two forward passes per parameter, so on a large model I'd check a random sample of entries."

# Further Reading

- [CS231n gradient-check notes](https://cs231n.github.io/neural-networks-3/): practical advice, including the **kink problem**. If a ReLU input is within reach of zero, the $+h$ and $-h$ points can land on different sides of the corner, and a correct gradient can look wrong. If one entry fails oddly, look for `z1` values near zero or try another seed.
- [micrograd](https://github.com/karpathy/micrograd): a tiny autograd engine that works on single numbers. It is a good next step after writing backward by hand.
