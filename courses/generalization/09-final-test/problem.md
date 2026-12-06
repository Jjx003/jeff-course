# Final test

Fourteen questions spanning the course. Feedback is held until you finish, so
commit to an answer rather than probing.

The questions are mostly about *reasoning* rather than recall — several give
you a situation and ask what to conclude. If you find yourself wanting to
compute something, that is the right instinct and the numbers are small
enough to do in your head.

Before starting, here is the whole course as a checklist. If any line is
unfamiliar, the module is worth a second pass first.

- A penalty is a prior; $\lambda = \sigma^2/\tau^2$. *(2)*
- A parameter the data does not constrain costs nothing, which is why
  adding parameters can be free. *(2)*
- Restriction biases remove solutions; soft biases reorder them. Flexibility
  and inductive bias are separate axes. *(2)*
- The U-shaped model-selection curve is a property of the prior, not a law. *(1, 2)*
- Hoeffding: $\sqrt{\log(1/\delta)/2n}$, and the union bound costs only
  $\sqrt{\log k}$. *(3)*
- The countable hypothesis bound splits a failure budget with a prior, so no
  $|\mathcal{H}|$ appears. *(4)*
- Expected risk $\le$ empirical risk $+$ description length. *(4, 5)*
- Effective dimension counts the directions the data pinned down; bigger
  models often have fewer. *(6)*
- Past the interpolation threshold the fit is fixed, so what improves is
  norm, compressibility and effective dimension. *(7)*
- A comparison is only as precise as the two models are similar; a noisy
  judge attenuates your effect, and selection inflates your winner. *(8)*
