# Checkpoint: Training and Systems

Eighteen questions on modules 14–16 and 26–28. Write out the arithmetic instead of guessing from the options, and keep the units beside each number.

Unless a question says otherwise:

- 1 GB is $10^9$ bytes, and "B" and "T" mean $10^9$ and $10^{12}$.
- Training work uses the $6ND$ estimate: $N$ parameters and $D$ training tokens.
- Adam state means standard moments in fp32, before activations.
- Bias-correction questions about the size of the error use $\beta_1=0.9$ and $\beta_2=0.999$.
- Decode questions assume bf16 weights and count only weight reads.
- "The first Adam step" means one parameter with a nonzero gradient, ignoring epsilon and weight decay.

After each question, name the formula or cause you used. If you chose the right answer for the wrong reason, review that section before moving on.
