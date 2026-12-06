# Hints

## The quantizer, step by step

Mapping $w \in [-s, s]$ onto integers $0 \dots L$ where $L = 2^{\text{bits}}-1$:

```python
scale = float(np.abs(w).max())          # s
levels = 2 ** bits - 1                  # L
codes = np.rint((w / scale + 1.0) / 2.0 * levels).astype(np.int32)
```

Read the inner expression: `w/scale` is in $[-1,1]$; `+1` moves it to
$[0,2]$; `/2` to $[0,1]$; `* levels` to $[0, L]$. Rounding gives integers.

Inverting reverses the steps:

```python
dequantized = (codes / levels * 2.0 - 1.0) * scale
```

Check it with `bits=32`: you should get back almost exactly `w`. A good test
is `quantize(w, 16)[0]` — should be very close to `w`, with error around
$10^{-5}$ relative.

## Expected numbers

- real labels: best bound **0.0848** at 8 bits;
- shuffled labels: best bound **0.5477** at 1 bit;
- gap **0.4630**;
- all four verdicts `True`.

If your real-label bound is near 0.16 and does not improve with fewer bits,
check that you are compressing the *quantized* payload and not the original
float64 array.

If your bounds are all 1.0, check the clip — `min(1.0, ...)` — is not being
applied before the sum, and that `complexity_bits` returns bits rather than
bytes. A factor of 8 there moves the penalty by $\sqrt{8} = 2.8$.

## The subtle mistake

Using the **unquantized** training error with the **quantized** file size.

It produces a much better-looking number and it is not a bound on anything.
The hypothesis you described in $C(h)$ bits is the quantized model; its
training error is the one that belongs in $\hat{R}(h)$. At 2 bits the
difference is 1% versus 30%, so this is not a small slip.

The general principle is worth keeping: **the two terms must describe the same
hypothesis.** Any time you see a suspiciously good bound, check that first.

## Check yourself

> The penalty at 4, 2 and 1 bits is essentially constant (0.0603, 0.0603,
> 0.0598) even though you are storing a quarter as many bits. Why does the
> file stop shrinking?
>
> **Answer:** because the payload is stored as `int16` regardless of the bit
> width — 200 bytes of integers plus 4 bytes of scale, always. What changes is
> how much *redundancy* those integers contain, and gzip's job is to remove
> it. By 4 bits the codes take only 16 distinct values across 100 weights,
> which gzip already encodes near its entropy; dropping to 2 bits removes
> some entropy but also runs into gzip's fixed overhead — the header, the
> Huffman table — which is a few dozen bytes no matter what.
>
> Two lessons. First, gzip's floor makes it a poor compressor for objects this
> small, and a bound on a 100-weight model is dominated by format overhead.
> Second, and more usefully: **the compressed size is a property of the
> compressor as much as the model.** Since any valid compressor gives a valid
> bound, this is a place where engineering effort translates directly into a
> better guarantee.

## Things worth trying

**Sweep $n$.** Rerun with $n \in \{1000, 5000, 20000, 50000\}$ and watch the
penalty fall like $1/\sqrt{n}$ while the training error stays put. At $n=1000$
the bound will be vacuous; the same model becomes certifiable purely by
collecting more data.

**Make the problem harder.** Raise `N_SIGNAL` from 5 to 50 and the weights
become less compressible — more of them are genuinely nonzero — so the bound
loosens even though training error is similar. This isolates the complexity
term, which the main lab does not.

**Try a better compressor.** Replace gzip with `lzma.compress(payload,
preset=9)` and see how much the bound improves for free. It is a legitimate
tightening: any program that outputs $h$ is an upper bound on $K(h)$.
