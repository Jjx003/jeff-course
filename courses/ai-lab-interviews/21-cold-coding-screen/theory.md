# Explain and Review

Use this page after your attempt. It contains questions, not the solution.

## Terms

- **Logit:** a raw score, before softmax turns scores into probabilities.
- **Negative log-likelihood (NLL):** minus the log of the probability given to the correct token. Lower is better. Probability 1 gives 0; probability 0.5 gives about 0.693.
- **Padding:** filler that makes rows the same length. It carries no information.

## Explain it in two minutes

Cover these points aloud, without reading your code line by line:

1. What goes in, what comes out, and what is ignored?
2. What could go wrong numerically, and how does your code avoid it?
3. What did you divide by, and why?
4. What are the time and extra-memory costs for `B` sequences, `T` positions and `V` vocabulary entries?
5. Which test would you show first, and which bug would it catch?

## Follow-up questions

- When would you report the average over tokens? When would you report the average over sequences?
- Two machines each return a token average. What else must they send so you can combine the results correctly?
- Returning `0.0` for an empty batch is a rule in this task. What could go wrong with it in a training dashboard? What would you propose instead?
- How would you write this with arrays instead of loops?

## Check your rehearsal

Answer yes or no. These are for practice and are not graded by the app.

- [ ] I restated the task and worked an example before coding.
- [ ] I ran the code early instead of waiting until the end.
- [ ] I worked out at least one expected test value without using my function.
- [ ] I kept Part A working when I added Part B.
- [ ] I said what I was unsure about.
- [ ] I can explain every line I wrote.

Choose one "no" to work on. Try the task again in a few days from a blank file.
