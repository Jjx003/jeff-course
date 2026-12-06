# Applying this

## The one-question test

Before hard-coding an assumption, say it out loud with the word "always" in
it.

- "Molecules are **always** rotation invariant." True. Constrain away.
- "Pixels **always** matter the same regardless of position." Not quite —
  photos have sky at the top and ground at the bottom, and faces are centred.
  Prefer, do not constrain.
- "Tokens **always** depend only on the previous 5." Obviously false.

If the sentence makes you flinch, you want a preference.

## Check yourself

> Your model has 1M parameters and gets 82% accuracy. You scale to 10M and get
> 79%. The 10M model architecturally contains the 1M model as a special case
> — you only widened the layers. What is the most likely explanation, and what
> is the *least* likely?
>
> **Answer:** the least likely explanation is "the bigger model overfits
> because it has more capacity". It contains the smaller model, so there
> exists a setting of its parameters that reproduces the 82% exactly. Capacity
> cannot be the problem; something is stopping you from reaching the good
> region.
>
> The most likely explanation is that widening changed the effective prior.
> With fixed initialization variance per weight, a wider layer's pre-activations
> have larger variance, so the function at initialization is different, the
> gradients have different scale, and your learning rate and weight decay —
> tuned at 1M — are now wrong. You changed two things and attributed the
> result to one.
>
> Practical follow-ups, roughly in order of expected payoff: re-tune learning
> rate and weight decay at the new size; check your initialization scales with
> width (this is what µP addresses); confirm you trained long enough, since
> bigger models often need more steps to reach the same loss.

## Spotting implicit biases in your own setup

An exercise worth doing once on a project you actually have. List every
decision that constrains or prefers solutions, and mark each H for hard or S
for soft:

- architecture family (H, usually)
- layer widths and depth (H on representable functions, S on which are easy)
- activation function (H)
- initialization distribution (S)
- optimizer and its hyperparameters (S)
- learning rate schedule (S)
- number of training steps / early stopping (S)
- weight decay, dropout, label smoothing (S)
- data augmentations (S)
- input normalization and tokenization (mostly H)
- loss function (H on what counts as good)

Most people can name two or three and are surprised by the length of the list.
The ones you did not deliberately choose are the ones worth examining first,
because they are defaults someone else picked for a different problem.

## A caution on the paper's framing

The paper argues hard for soft biases, and the argument is good. Two honest
qualifications it gives less space to:

**Soft biases cost compute.** A convnet is not just a prior; it is also far
cheaper than an MLP that emulates one, because parameter sharing reduces both
memory and FLOPs. When people choose convolution today it is frequently for
efficiency rather than for the inductive bias, and that reason survives the
argument entirely.

**"Enough data" is doing work.** Transformers beat convnets on images *given
enough data*. Below that threshold the constrained model wins, and plenty of
real problems live below it. The claim is about which direction to move as
data grows, not that constraints are never right.

## Further reading

The theory page lists the primary sources. If you only read one, make it the
residual pathway priors paper — it is the cleanest controlled experiment on
soft versus hard versions of the same bias, and the figures make the argument
faster than the prose does.
