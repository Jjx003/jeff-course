# Deck: Fundamentals

Forty cards to help you recall the ideas from the last two modules. Missing a card is normal: it tells the scheduler what to show you again.

## Turn symbols into a sentence

Before you flip a card with an equation, work out what it says. Take this one:

$$\frac{\partial L}{\partial W} = X^{\top}\frac{\partial L}{\partial Z}$$

1. **Name the pieces.** $L$ is the loss, $W$ the weights, $X$ the inputs, $Z = XW + b$ the outputs.
2. **Say the left side as a question.** "If I nudge each weight, how does the loss change?"
3. **Say the right side as an action.** "Multiply each input by its output's gradient, then add over the examples."
4. **Check with shapes.** $(n_{in}, m)\times(m, n_{out}) = (n_{in}, n_{out})$, the shape of $W$.

If you can do steps 2 and 3, you understand the card even if the symbols come slowly.

## A few cards go beyond the reading

| Term | Plain meaning | Small example |
|---|---|---|
| **He initialization** | Start weights with variance $2/n_{in}$, where $n_{in}$ is the number of inputs. The 2 makes up for ReLU zeroing about half its inputs. | 200 inputs: variance 0.01, standard deviation 0.1 |
| **Jacobian** | Table of first derivatives: one row per output, one column per input | 3 inputs, 2 outputs: $2\times3$ |
| **Hessian** | Table of second derivatives of one scalar output, describing curvature | 3 inputs: $3\times3$ |
| **Entropy** $H(p)$ | Average surprise from the true distribution $p$ itself | Fair coin: $\ln 2 \approx 0.693$ |
| **KL divergence** | *Extra* average surprise from predicting with $q$ when $p$ is true. Cross-entropy is entropy plus this extra. | Zero when $q = p$ |
| **Perplexity** | $e^{\text{mean loss}}$: the effective number of equally likely choices | Loss $\ln 4$: perplexity 4 |

## How to use this deck

1. Say your answer aloud before you flip. For a formula, write it down.
2. Grade what you produced. If the answer only looked familiar after flipping, choose *Again*.
3. If the same card keeps failing, return to its small example in the fundamentals reading.

A session introduces up to 12 new cards, so you do not need to learn all 40 today. After this first pass, the [Review](/review) queue brings them back when they are due.
