# Final: Mock Technical Screen

Thirty-five questions drawn from every unit of the course, in the format of a rapid-fire technical discussion.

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
| Attention, position, norms | modules 6–12 |
| Accounting, memory, FLOPs | modules 13–14 |
| Optimizers, schedules, precision | modules 15–20 |
| Scaling, parallelism | modules 21–24 |
| Inference, serving, sampling | modules 25–28 |
| Post-training, RL | modules 29–31 |
| Tokenization, data, evaluation | modules 32–34 |
| Math | modules 35–38 |

Keep using the [Review](/review) queue, and retake this test in about two weeks. A higher score is encouraging, though some of the gain may come from remembering these questions.

## What the score can tell you

A score of 80% or more suggests good recall of the topics sampled here. It does not show that you can write code or handle follow-up questions. Practise those separately:

- **Coding:** redo modules 3, 7, 8, 9, 10, 16, 18, 26, 30, 33, and 40 from the starter files, with a timer and no assistant.
- **Discussion:** ask someone to question your answers, or record yourself and check whether each answer gives a reason.

---

## After this: the appendix

The four modules below this test are optional and sit outside your progress bar. They are deep dives on material the main track deliberately covers in a paragraph, for learners who want more depth on a topic relevant to their interviews:

| | Take it if |
|---|---|
| **Mixture-of-Experts** | you are asked "how would you scale this further" and want a better answer than "make $d$ bigger" |
| **Reasoning and Test-Time Compute** | you want to explain how reasoning models use extra computation when answering |
| **Long Context and Efficient Attention** | you are interviewing anywhere that serves long contexts, or want to understand multi-head latent attention (MLA) |
| **Agents and Long-Horizon Work** | the team you are talking to builds agents |

None of them are prerequisites for anything. Read the ones that match where you are interviewing.
