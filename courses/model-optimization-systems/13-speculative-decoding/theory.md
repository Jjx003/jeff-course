# A simple speedup model

Before any algebra, be clear about where the saving comes from, because it is
not where people usually assume.

Speculative decoding does **not** make the target model faster, and it does not
skip target computation. It runs the target model on every position it commits.
What changes is the *shape* of the work. Decoding one token at a time means one
target forward pass per token, each with a single row of work — the
memory-bound regime from module 2. If you already have $k$ guessed tokens in
hand, the target can score all $k+1$ positions in a **single** forward pass,
because their inputs are all known in advance. That is prefill's shape, not
decode's, and it costs barely more than a single-token pass on a memory-bound
machine.

So the trade is: spend a few cheap draft steps to buy the right to do one
target pass with $k+1$ rows instead of one. The model below counts how often
that trade pays.

Let:

- $k$ be the draft length,
- $a$ be the probability that a drafted token is accepted, assumed constant,
- $c_d$ be draft cost per token measured in target-step units,
- target verification cost be 1 unit.

If accepting token $i$ requires all previous draft tokens to have been accepted,
then token $i$ is committed only when $i$ independent coins all come up heads,
which under the constant-acceptance assumption has probability $a^i$. Getting
from there to an expectation takes one move that is usually skipped: the number
of accepted tokens is a *count*, and a count is a sum of indicators, one per
position, so linearity of expectation turns it into a sum of probabilities:

$$
E[\text{accepted draft tokens}]
= E\Bigl[\sum_{i=1}^{k} \mathbf{1}[\text{token } i \text{ accepted}]\Bigr]
= \sum_{i=1}^{k} \Pr[\text{token } i \text{ accepted}]
= \sum_{i=1}^{k} a^i
$$

If the target verification pass also yields one correction or fallback token,
the rough committed-token count is:

$$
E[\text{committed tokens}] = 1 + \sum_{i=1}^{k} a^i
$$

Draft cost is:

$$
\text{cost} = 1 + kc_d
$$

So the simplified speedup estimate is:

$$
\text{speedup} \approx
\frac{1 + \sum_{i=1}^{k} a^i}{1 + kc_d}
$$

When $a \ne 1$, the finite geometric sum has a closed form. Call the sum $S$;
multiplying by $a$ shifts every term one place to the right, so subtracting
cancels everything except the two ends:

$$
S - aS = a - a^{k+1}
\quad\Longrightarrow\quad
\sum_{i=1}^{k} a^i = S = \frac{a(1-a^k)}{1-a}
$$

When $a = 1$, the sum is simply $k$.

The committed-token numerator collapses to a clean closed form. Adding the
guaranteed fallback token,

$$
1 + \sum_{i=1}^{k} a^i
= \frac{(1-a) + a(1-a^k)}{1-a}
= \frac{1 - a^{k+1}}{1-a},
$$

which is exactly the expected number of tokens committed per verification step
derived in the original speculative-decoding analysis (Leviathan et al.). As
$k \to \infty$ with $a < 1$ it saturates at $1/(1-a)$.

**Key idea:** no matter how long the draft, a constant per-token rejection
probability caps the average advance at $1/(1-a)$. At $a = 0.8$ that ceiling is
5 tokens per verification. Drafting 8 already commits $(1 - 0.8^9)/0.2 \approx
4.33$ tokens per step; drafting 20 commits $(1 - 0.8^{21})/0.2 \approx 4.95$. The
extra 12 drafted tokens buy about 0.6 tokens per step, and their cost usually
outweighs that: at a draft cost of $c_d = 0.08$ target steps per token, the
speedup estimate above falls from $4.33/1.64 \approx 2.6$ at $k = 8$ to
$4.95/2.60 \approx 1.9$ at $k = 20$. Draft length is a parameter to tune against
the acceptance rate you actually measure, never one to maximize.

![Chart of expected tokens generated per iteration against acceptance rate alpha, for draft lengths gamma of 1, 3, 5, 7, and infinity](/courses/model-optimization-systems/specdec-fig2-expected-tokens.png)

*Figure 2 from Leviathan et al. (CC BY 4.0), plotting the same closed form. The
spread between the $\gamma$ curves is what matters: at $\alpha = 0.6$ the
curves for $\gamma = 5$, $7$, and $\infty$ are nearly on top of each other, so
drafting past 5 buys almost nothing. At $\alpha = 0.9$ they separate sharply
and long drafts pay. Draft length should track acceptance, and the chart shows
by roughly how much.*

## Why the first rejection matters

Speculative verification accepts a prefix. If the first three draft tokens are
accepted and the fourth is rejected, tokens after the fourth cannot be trusted
under that branch. They were conditioned on a token the target did not accept.
This is why the model uses $a^i$ rather than $ka$.

For $k = 4$ and $a = 0.75$:

| Token position | Commit probability |
|---|---:|
| 1 | $0.75$ |
| 2 | $0.75^2 = 0.5625$ |
| 3 | $0.75^3 = 0.421875$ |
| 4 | $0.75^4 = 0.31640625$ |

The fourth token can be individually "good" with probability $0.75$, but it
only reaches the output if the first, second, and third draft tokens were also
accepted.

## What the formula hides

The simplified estimator is intentionally clean. Real serving systems have more
moving parts:

- **KV-cache behavior.** Draft and target may each need cache space. If adding a
  draft model reduces batch size or causes cache paging, the theoretical win
  can vanish.
- **Verification kernels.** Verifying $k$ positions is not always identical to a
  normal prefill or decode step. Attention shape, cache reads, and logits
  extraction affect latency.
- **Scheduler effects.** Continuous batching systems already mix requests at
  token granularity. Speculative decoding changes how many tokens a request may
  commit per scheduler iteration.
- **Sampling temperature.** Discussed on its own below, because neither the
  "higher is always worse" nor the "higher is always better" story survives
  the identity $\alpha = 1 - D_{TV}$.
- **Domain skew.** Acceptance may be high for code boilerplate and low for
  creative writing, even with the same model pair.
- **Tail latency.** Average speedup is not enough. If occasional low-acceptance
  requests monopolize memory or queue slots, p95 latency can get worse.

This does not make the formula useless. It makes the formula a first pass:
enough to reject bad ideas early, not enough to certify a deployment.

## What temperature does to acceptance

The question this section answers is a practical one: if you benchmark
speculative decoding with greedy decoding and then serve with sampling, how much
of the speedup survives? Write $p_T$ and $q_T$ for the target and draft
next-token distributions after both models' logits are divided by the sampling
temperature $T$. The identity from the reading, $\alpha = 1 - D_{TV}(p_T, q_T)$
(its $\alpha$ is this page's $a$), tells you what acceptance *is* at every
temperature. It does not, by itself, tell you which way acceptance moves as $T$
changes, and the two endpoints show why.

**As $T \to 0$**, both distributions collapse onto their argmax. The draft
proposes its top token $x$ with $q_T(x) = 1$, and the ratio rule accepts it with
probability $\min(1, p_T(x)/1)$, which is 1 if $x$ is also the target's top
token and 0 otherwise. So at $T \to 0$ the $\min(1, p/q)$ rule *is* the greedy
equality check, not a different algorithm, and averaged over positions
$\alpha(T \to 0)$ is the pair's **top-1 agreement rate**.

**As $T \to \infty$**, both flatten toward the uniform distribution over the
same vocabulary, $D_{TV} \to 0$, and $\alpha \to 1$. That limit is true and
useless: nobody serves at $T = 5$.

Between the two ends nothing forces acceptance to be monotone. A three-token
example is enough to see it. Give the target logits $(2, 1, 0)$ and the draft
logits $(2, 0, 1)$: the models agree on the top token and disagree about which
of the other two comes second.

> **Derivation (the toy pair at $T = 1$):** Softmax divides each $e^{z}$ by the
> sum, and both models share the normalizer $e^2 + e + 1 \approx 11.107$, so
> $p_1 \approx (0.665, 0.245, 0.090)$ and $q_1 \approx (0.665, 0.090, 0.245)$.
> Acceptance is $\sum_x \min(p_1(x), q_1(x))$, which takes the shared top
> entry and the smaller of each swapped pair:
>
> $$\alpha(1) = \frac{e^2 + 1 + 1}{e^2 + e + 1} \approx \frac{9.389}{11.107} \approx 0.845$$
>
> At $T \to 0$ both put all mass on token 1, so $\alpha = 1$. Repeating the
> computation with logits divided by $T$ gives the rest of the table.

| Temperature | $\alpha = 1 - D_{TV}(p_T, q_T)$ for the toy pair |
|---:|---:|
| $\to 0$ | 1.000 |
| 0.5 | 0.899 |
| 1.0 | 0.845 |
| 2.0 | 0.879 |
| 5.0 | 0.940 |

Acceptance falls from 1 and then recovers. At low temperature only the top
token carries mass, and the two models agree on it. As $T$ rises, the tails
start to carry probability, and $D_{TV}$ charges for every disagreement there.
Only well past $T = 1$ does the flattening toward uniform win. Swap the setup
(models that disagree on the top token but have similar tails) and the curve
starts at 0 and rises instead. Which story you get is a property of the pair.

For real model pairs in the temperature range you actually serve, the measured
direction is mostly downward. Leviathan et al. (Table 3 of arXiv 2211.17192)
report $\alpha$ at $T = 0$ and $T = 1$ for each pair they test:

| Target / draft (task) | $\alpha$ at $T = 0$ | $\alpha$ at $T = 1$ |
|---|---:|---:|
| T5-XXL / T5-small (English-German) | 0.75 | 0.62 |
| T5-XXL / T5-large (English-German) | 0.82 | 0.71 |
| T5-XXL / T5-small (CNN/DM summarization) | 0.65 | 0.53 |
| LaMDA 137B / LaMDA 100M (dialog) | 0.61 | 0.57 |
| LaMDA 137B / LaMDA 8B (dialog) | 0.75 | 0.74 |
| GPT-like 97M / GPT-like 6M (lm1b) | 0.88 | 0.89 |

Across their whole table, most pairs lose acceptance going from greedy to
$T = 1$, by up to thirteen points. A few are unchanged (LaMDA 2B and the
97M model's unigram and bigram baselines), and the only gain is the 97M/6M
pair, by one point. That matches the toy picture: a small draft learns the target's mode
more readily than the shape of its tails, and $T = 1$ is where the tails count.

**Key idea:** acceptance is a property of the model pair *at the temperature
and truncation you serve*. The identity pins down both endpoints; the middle is
empirical. Measure $\alpha$ under your production sampling settings, and do not
size a deployment from a greedy benchmark.

Truncation makes this worse, not better. Top-$k$ and top-$p$ are usually applied
alongside temperature, and they make $p$ and $q$ **sparse**. A token inside the
draft's nucleus but outside the target's has $p(x) = 0$, so it is rejected with
certainty. Two models rarely agree on where their nucleus boundaries fall, so
truncation can cut $\alpha$ further than temperature alone. If acceptance drops
after a change to sampling settings, check the truncation set as well as $T$.

The general habit is the one this course keeps returning to: when a system has a
closed-form model, use it to separate what is forced from what has to be
measured, here the two endpoints from everything in between.

## Choosing a draft length

The best $k$ is rarely a universal constant. Larger $k$ increases possible
tokens per verification step, but the marginal probability $a^i$ shrinks. The
fifth drafted token may be cheap, but it is only useful when the first four were
accepted.

Treat $k$ as continuous and differentiate the closed form above, writing
$L = -\ln a > 0$ so that $\partial a^{k+1}/\partial k = -L\,a^{k+1}$. Try it
before opening the box; it is one quotient rule.

> **Derivation (the first-order condition):** Up to the constant $1/(1-a)$,
> the speedup is $f(k) = (1 - a^{k+1})/(1 + kc_d)$. By the quotient rule,
>
> $$f'(k) = \frac{L\,a^{k+1}(1 + kc_d) - c_d\,(1 - a^{k+1})}{(1 + kc_d)^2}$$
>
> The numerator vanishes when $L\,a^{k+1}(1 + kc_d) + c_d\,a^{k+1} = c_d$, and
> factoring $a^{k+1}$ out of the left side gives the condition below.

$$
a^{k+1}\bigl[L(1 + kc_d) + c_d\bigr] = c_d
$$

This is transcendental and has no clean closed-form root, which is itself
informative — there is no memorable formula for the best draft length, so the
practical answer is to compute it or adapt to it.

![Two-panel chart: expected speedup against draft length for several acceptance rates with the maximizing k marked, and the maximizing k against acceptance rate for three draft costs](/courses/model-optimization-systems/specdec-optimal-k.svg)

Three things in that picture are worth internalizing. The optimum is **interior**
— overshooting $k$ costs you real throughput, because you pay for every drafted
token whether or not it survives. The optimum **moves a long way** with
acceptance: at the left panel's draft cost of $c_d = 0.08$ it runs from
$k = 3$ at $a = 0.5$ to $k = 11$ at $a = 0.9$, and the right panel shows the
whole range shifting with draft cost ($k = 4$ to $19$ at $c_d = 0.02$, $k = 1$
to $7$ at $c_d = 0.20$). A single tuned constant is wrong for most of your
traffic. And the peaks are
**flat**, which is the saving grace: being off by two or three is nearly free,
so an adaptive controller that tracks the recent acceptance rate captures almost
all of the available gain without any search.

A serving stack can choose $k$ dynamically using signals such as:

- recent acceptance rate for the request,
- prompt or route type,
- temperature and top-p settings,
- available GPU memory,
- active batch size,
- target model size,
- whether grammar constraints are active.

In practice, dynamic control matters because speculative decoding is a systems
feature, not a pure model feature. The same model pair can behave differently on
chat, code, JSON extraction, retrieval-grounded summarization, and protein
sequence annotation.

## Where the geometric model stops applying

Everything above assumes a **linear** draft: one chain of $k$ tokens, accepted
as a prefix, with a constant per-token acceptance probability. Both assumptions
are approximations, and the two main modern refinements break them deliberately.

**Tree drafting.** Instead of one chain, propose a tree of candidate
continuations and verify all of them in a single target pass, using an attention
mask that encodes the tree structure so each node attends only to its ancestors.
The target now evaluates many possible futures for roughly the cost of one long
sequence, and the committed path is the deepest accepted root-to-node path.
Expected accepted length rises for the same number of target passes. The
geometric formula no longer applies — the answer depends on the tree's shape,
and choosing that shape (wide and shallow for high-entropy positions, narrow and
deep for low-entropy ones) becomes the tuning problem that $k$ used to be.

**Drafting in feature space.** EAGLE's observation is that token sequences are a
bad thing to predict and hidden-state sequences are a much better one: features
evolve smoothly where tokens jump discretely. So the draft head predicts the
target model's own second-to-top-layer hidden state for the next position, then
runs it through the *target's* LM head to get a token distribution. Two
consequences follow. The draft is tiny, because it reuses the target's
embedding and output layers rather than learning its own. And it is
better-conditioned, because the regularity it exploits is real. EAGLE also
resolves the ambiguity that pure feature prediction leaves — a feature vector
under-determines the next token — by conditioning on the token actually sampled
one step ahead.

Neither changes the correctness argument. The proof in the reading placed no
constraint whatsoever on where proposals come from, so a tree, a feature-space
head, an n-gram table scraped from the prompt, or a grammar-constrained
generator are all admissible drafts. This is the practical payoff of a theorem
with weak hypotheses: the proposal mechanism became a free design space, and the
last few years of work in this area have been people exploring it.

| Draft source | Extra weights | Where it wins |
|---|---|---|
| separate small model | a full second model | general traffic, easy to reason about |
| self-speculation / early exit | none | when the target supports it architecturally |
| EAGLE-style feature head | small head, reuses target embeddings | best acceptance per parameter |
| tree drafting | orthogonal to the above | high-entropy sampling, uncertain positions |
| prompt lookup / n-gram | none at all | summarization, RAG, code edits, any copying task |
| grammar-aware | none | JSON, tool calls, SQL, constrained formats |

The last row deserves a note, because it is the cheapest win on this list and
the most often skipped. When output must satisfy a grammar, large stretches of it
are *determined* — the closing brace, the quote after a key, the comma. A draft
that knows the grammar proposes those with certainty and gets them accepted with
certainty. No model required, and $\alpha$ near 1 on exactly the tokens a neural
draft would have wasted a forward pass on.

## A biological systems analogy

In protein modeling, the analogous formula is not about accepted tokens. It is
about candidate funnels. Suppose a cheap screen costs $c_s$ per sequence and an
expensive structure or affinity model costs 1 unit per sequence. If the screen
retains fraction $r$ of candidates while preserving most true positives, the
rough cost per original candidate is:

$$
c_s + r
$$

The gain over running the expensive model on everything is about:

$$
\frac{1}{c_s + r}
$$

This is not speculative decoding, but it shares the same warning. A cheap screen
that is not cheap enough, or that filters out the biological signal you care
about, is not an optimization. It is a way to get wrong answers faster.

## Going deeper

- Fast Inference from Transformers via Speculative Decoding: https://arxiv.org/abs/2211.17192
- Accelerating Large Language Model Decoding with Speculative Sampling: https://arxiv.org/abs/2302.01318
- EAGLE speculative sampling: https://arxiv.org/abs/2401.15077
- TensorRT-LLM speculative decoding examples: https://developer.nvidia.com/blog/boost-llama-3-3-70b-inference-throughput-3x-with-nvidia-tensorrt-llm-speculative-decoding/
- Medusa, multiple decoding heads with tree attention: https://arxiv.org/abs/2401.10774
- SpecInfer, tree-based speculative inference and verification: https://arxiv.org/abs/2305.09781
- Prompt lookup decoding, an n-gram draft with no model at all: https://github.com/apoorvumang/prompt-lookup-decoding
- vLLM documentation on speculative decoding: https://docs.vllm.ai/en/latest/features/spec_decode.html
