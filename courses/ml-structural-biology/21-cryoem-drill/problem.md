# Drill: cryo-EM arithmetic

Ten item types covering the numbers behind modules 18–20: sampling limits, box
sizes, the CTF's first zero, dose, averaging, orientation search cost, and
dataset size.

These are the estimates a cryo-EM methods talk assumes you can do in your head.
When a speaker says "we collected at 1.1 Å per pixel in a 384 box", you should
immediately know the Nyquist limit is 2.2 Å and the box is 422 Å across — and
therefore whether the claimed 2.4 Å reconstruction is near the sampling limit.

Answers are whole numbers unless a decimal is requested.

**Pitfall:** Two items here involve signal-to-noise, and they use the two
different conventions from module 18 on purpose. A stated SNR value is a ratio of
**powers**; the $\sqrt{N}$ averaging gain is an **amplitude** rule. Convert a
power SNR to an amplitude SNR by taking its square root *before* applying
$\sqrt{N}$, and the arithmetic comes out. Mixing them is the one mistake this
drill is built to catch.
