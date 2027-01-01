# Technical knowledge check

These 35 questions sample core and optional specialist topics. Use this test to choose what to review. If you skipped a specialist unit, mark it as new material rather than treating it as a gap in the core.

**This is a test, not a quiz.** Feedback waits until the end, so you can see what you recall without help along the way.

## How to take it

**Answer aloud before selecting.** Recognizing an option is easier than producing an explanation, and an interview usually asks for the explanation.

**Work without notes.** This gives you a clearer picture of what to review.

**Mark uncertain answers, even if they turn out to be correct.** A lucky guess still points to something worth reviewing.

## Worked example: learning from a miss

This question is not in the test: *"How much memory do the weights of a 7B-parameter model need in fp16?"*

Suppose you answered 28 GB.

1. **Rebuild your reasoning.** You calculated $7 \times 10^9 \times 4$ bytes.
2. **Find the first wrong step.** The multiplication is right, but fp16 uses 2 bytes per number. The answer is 14 GB.
3. **Name the gap.** It is number formats, not memory arithmetic in general.
4. **Try a new case without notes.** For 13B parameters in bf16, also 2 bytes each, the weights need 26 GB.

"Review accounting" would have been too broad. "Recall bytes per number format, then redo two cases" is something you can practise today.

## After

Look for patterns in your misses and uncertain answers:

| Missed in | Go back to |
|---|---|
| Fundamentals, backprop | modules 2–5 |
| Attention, position, norms | modules 8–13 |
| Accounting, memory, FLOPs | modules 14 and 26 |
| Optimizers, schedules, precision | modules 15–16 and 27–29 |
| Scaling, parallelism | modules 30–32 |
| Inference, serving, sampling | modules 17 and 33–34 |
| Post-training, RL | modules 35–36 |
| Tokenization, data, evaluation | modules 18 and 37 |
| Math | modules 23–25 |

Keep using the [Review](/review) queue, and retake this test in about two weeks. A higher score is encouraging, though some of the gain may come from remembering these questions.

## What the score can tell you

A score of 80% or more suggests good recall of the topics sampled here. It does not show that you can write code or handle follow-up questions. Practise those separately:

- **Coding:** take the [cold coding screen](/tracks/ai-lab-interviews/problems/cold-coding-screen) without notes.
- **Discussion:** try a fresh case in the [live mock](/tracks/ai-lab-interviews/problems/live-interview).

---

## Choose a specialist topic

After the offer lesson, modules 49–52 explore four topics in more depth:

| | Take it if |
|---|---|
| **Mixture-of-Experts** | you are asked "how would you scale this further" and want a better answer than "make $d$ bigger" |
| **Reasoning and Test-Time Compute** | you want to explain how reasoning models use extra computation when answering |
| **Long Context and Efficient Attention** | you are interviewing anywhere that serves long contexts, or want to understand multi-head latent attention (MLA) |
| **Agents and Long-Horizon Work** | the team you are talking to builds agents |

None of them are prerequisites for anything. Read the ones that match where you are interviewing.
