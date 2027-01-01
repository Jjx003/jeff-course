# Backprop From Scratch

You will write a small classifier's forward and backward passes in numpy, then test them. Each backward line is a rule you have already seen: a linear layer, a ReLU, or softmax with cross-entropy.

The model is a two-layer **MLP** (multi-layer perceptron): linear → ReLU → linear → softmax cross-entropy.

## Read the shapes first

| Letter | Meaning | Value in the starter |
|---|---|---|
| `N` | examples in the batch | 16 |
| `D` | input features per example | 5 |
| `H` | hidden units | 7 |
| `C` | classes | 3 |

So `x` is `(16, 5)`: 16 rows, 5 numbers each. The sizes all differ on purpose, so many wrong transposes will fail immediately.

| Value | What it is | Shape |
|---|---|---|
| `z1 = x @ W1 + b1` | hidden scores before ReLU | `(N, H)` |
| `h1 = relu(z1)` | hidden activations | `(N, H)` |
| `z2 = h1 @ W2 + b2` | logits, one per class | `(N, C)` |
| `y` | correct class of each example, as an integer | `(N,)` |
| `loss` | mean over examples of `-log p(correct class)` | one number |

In code, `dz2` means "gradient of the loss with respect to `z2`." It has the same shape as `z2`.

## What to implement

Fill in the four `TODO` blocks in order.

1. **`forward`** returns `(loss, cache)`. The cache is a dictionary holding what backward needs: `x`, `y`, `z1`, `h1` and `probs`. The supplied `log_softmax` returns log-probabilities, so `np.exp` of its output gives `probs`.
2. **`backward`** returns gradients for `W1`, `b1`, `W2` and `b2`. Work from the loss back towards the input.
3. **`numerical_gradient`** nudges one parameter at a time and measures how the loss changes.
4. **`relative_error`** compares two gradients fairly whether they are large or small.

Two numpy pieces you will need:

- `logp[np.arange(n), y]` picks one entry per row. With `y = [2, 0]` it selects `logp[0, 2]` and `logp[1, 0]`.
- `z1 > 0` is an array of true/false values. Multiplying by it keeps an entry (×1) or zeroes it (×0).

## Hints for backward

- Start with `dz2 = (probs - onehot) / N`. The loss is a mean, so each example contributes `1/N` of it. Divide here, and nowhere else.
- `dW2` must be `(H, C)`. You have `h1` `(N, H)` and `dz2` `(N, C)`. Which one needs a transpose so that `N` is summed away?
- ReLU acts on each number separately, so its backward step is an elementwise multiply.
- `b1` and `b2` are added to every row, so their gradients sum over axis 0.

The Deep Dive works through a tiny network you can follow by hand.

## How your work is checked

- **Finite differences:** each gradient matches the measured slope to a relative error below `1e-7`.
- **Autograd:** loss and gradients match the same model in PyTorch to within `1e-10`.
- **Training:** 20 steps of gradient descent lower the loss every time, ending below 0.1.

The initial loss should be about 1.252. For comparison, guessing three classes evenly gives $\ln 3 \approx 1.099$. Random weights can start a little worse than that.

## Suggested pace

First time through, use the notes and print shapes freely. Once it passes, try again from a blank `backward` with autocomplete off and a 35-minute timer. That second attempt is the interview practice.
