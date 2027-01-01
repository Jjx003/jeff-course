# A Third Axis

Pretraining scaling says: to make the model better, make it bigger and feed it more. Test-time scaling says: leave the model alone and let it spend more compute on the question in front of it.

**Key idea:** These are not interchangeable. Pretraining compute is paid once and amortized over every query forever. Test-time compute is paid on every single query, by every user, for as long as the model is deployed. A lab weighing them is comparing a capital cost against an operating cost, which is why the interesting deployments distil an expensively-trained reasoning model down into something cheap to run.

**Tiny example (made-up prices):** spending an extra \$10M on training and serving a billion queries adds 1 cent per query, and the figure shrinks with every further query. Thinking for an extra 5,000 tokens at \$2 per million tokens also adds 1 cent per query, but it never shrinks.

## RLVR: what actually changed

The recipe that produced this generation is simpler than the one it replaced. **RLHF** is reinforcement learning from human feedback; **RLVR** is reinforcement learning from verifiable rewards. In both, the model (the **policy**) samples answers, each answer gets a number (the **reward**), and training makes high-reward answers more likely. What changed is where the number comes from:

```python
reward = reward_model(prompt, answer)               # RLHF: a learned guess at human taste
reward = float(extract_answer(answer) == expected)  # RLVR: a check, 1.0 or 0.0
```

| | RLHF (module 29) | RLVR |
|---|---|---|
| Reward source | learned reward model | a checker: does the answer match, do the tests pass |
| Hackable? | yes, and reliably so | much less — only through gaps in the checker, such as weak tests |
| Needs preference data | yes, at scale | no |
| Works where | anything humans can rank | anything you can verify |
| KL to reference | essential, or it collapses | much less load-bearing |

**KL to reference** is a penalty for drifting from the starting model. KL divergence measures how differently two models spread probability over the next token: 0 if they agree exactly, larger as they diverge. A "KL budget" is how much drift you tolerate.

**Intuition:** The whole difficulty of RLHF is that your reward is a *proxy*, so the policy learns to exploit the proxy and you spend your KL budget holding it back. A good checker measures the goal itself, or very nearly. You can push much harder against it, for much longer, which is what makes the long training runs in this regime possible.

The catch is scope. RLVR needs a verifier, so it applies cleanly to mathematics, code, and formal tasks, and awkwardly to everything else. Extending it — LLM judges, rubric rewards, unit tests generated on the fly — is one of the live research directions, and "how would you get verifiable rewards for *this* domain" is a good question to have opinions about.

## Why the outputs get longer

**Intuition:** Nobody rewards length. Length emerges because, within an episode, spending more tokens raises the chance of hitting a correct answer, and the correct answer is the only thing being rewarded. Backtracking, restating the problem, and checking work are all instrumentally useful, so the policy finds them.

Two consequences worth being able to state:

- **Length is a symptom, not the mechanism.** Forcing a non-reasoning model to emit more tokens does not confer the capability. The tokens have to be doing work.
- **It biases the optimizer.** Because the loss is typically a mean over tokens, longer wrong answers get their per-token penalty diluted. If a wrong answer carries a penalty of $-1$, averaging over its own tokens gives $-0.1$ per token for a 10-token answer but $-0.01$ for a 100-token one, so rambling while wrong is punished less. This is a real, documented bias — it is the second half of the Dr. GRPO critique you met in module 29 — and it is why implementations pay attention to whether they normalize by token count or by sequence.

## Where the compute stops paying

![Two panels. Left: accuracy against samples drawn on a log axis, with pass@k curves for three per-sample accuracies rising steeply toward 100 percent while flat dashed lines mark much lower majority-vote ceilings. Right: accuracy against reasoning tokens spent per problem on a log axis, three curves rising roughly linearly in log compute before flattening at different ceilings.](/courses/ai-lab-interviews/test-time-compute.svg)

Both panels are models, not measurements — they are there to fix the *shape* in your head. Both use a **log axis**, where each equal step to the right *multiplies* the compute (1, 10, 100) instead of adding to it.

**Pitfall (left panel — the pass@k illusion):** If you draw $k$ independent samples, each right with probability $p$, the chance at least one is right is $1-(1-p)^k$, which climbs fast. Read it inside out: $1-p$ is the chance one sample is wrong, raising it to $k$ gives the chance *all* $k$ are wrong, and subtracting from 1 leaves "not all wrong". With $p = 0.2$ and $k = 10$: $0.8^{10} \approx 0.11$, so pass@10 is about 89%. Headline "pass@256" numbers are real but they answer a question you usually cannot ask in production: *which* of those 256 was right? With a verifier you can find out, and pass@k is a legitimate deployed metric. Without one you fall back to majority voting, which is capped by how often the modal (most common) answer is correct — a ceiling that does not move no matter how many samples you draw. Suppose a problem draws the right answer 20% of the time but one tempting wrong answer 35% of the time: more votes only make the wrong winner more certain, while a checker would find the right answer easily. This is exactly why verifiable domains and open-ended ones behave so differently, and it is the single most common place people overclaim.

![Decision diagram: draw k independent samples at temperature above zero. If a checker exists, a verifier tests each sample and any passing one is shipped, so success is pass@k = 1 - (1 - p)^k, 89 percent by ten samples at p = 0.2. With no checker, a majority vote takes the most common final answer, capped by how often the modal answer is right, a ceiling more samples cannot raise.](/courses/ai-lab-interviews/verifier-vote.svg)

**Right: diminishing returns, per problem.** Accuracy rises roughly linearly in log compute (each *doubling* of tokens buys about the same number of points, so going from 1k to 2k tokens helps as much as going from 8k to 16k) and then saturates at whatever that problem's ceiling is. The three curves are the three cases you should have ready:

- **Within reach** — thinking longer converts to accuracy. This is the case everyone pictures.
- **At the edge** — thinking longer helps, then plateaus below 100%.
- **Out of reach** — thinking longer produces long, confident, wrong reasoning. Compute spent here is pure loss, and it looks exactly like the productive case from the outside.

The practical corollary is that the interesting engineering is **adaptive**: decide how long to think based on the problem, not on a fixed budget. Getting that decision right is worth more than a larger fixed budget, because a fixed budget simultaneously overspends on easy problems and underspends on hard ones.

## Distillation

**Distillation** here means training a small model (the student) to imitate a strong one (the teacher). The training data is the teacher's **reasoning traces**, its written-out working plus final answer. Supervised fine-tuning on those traces transfers a surprising amount of the capability, at a small fraction of the training cost. Distilled small models beat same-size models trained with RL directly.

**Gotcha:** What you should be careful about claiming: this transfers the *behaviour*, and it inherits the teacher's ceiling. The distilled model has not discovered anything; it has been shown what discovery looks like. Whether that difference matters is an open question and a good one to be thoughtful about rather than confident on.

## Faithfulness

**Key idea:** The chain of thought is not a transcript of the computation. It is text the model generated, which influences later tokens through the context — genuinely causal, but not a window into the forward pass. Models can and do produce reasoning that does not reflect the actual reason for the answer.

This is why several labs deliberately do **not** train against the content of the chain of thought: optimizing the visible reasoning teaches the model to produce reasoning that scores well, which destroys whatever monitoring value it had. Keeping the CoT unoptimized so it stays usable for oversight is a real safety argument, and one worth being able to make in a research discussion.

## How this changes evaluation

- A single accuracy number is now meaningless without a compute budget attached. "83% on AIME" is not a claim until you say at what token budget and with how many samples.
- Contamination gets worse, not better: reasoning benchmarks are small, heavily discussed, and the traces themselves leak into training corpora.
- Comparing an RL-trained model against a distilled one at equal parameter count compares two different things.

If an interviewer shows you a benchmark table from a reasoning model, the first question to ask is what the inference budget was. Asking it is the signal.
