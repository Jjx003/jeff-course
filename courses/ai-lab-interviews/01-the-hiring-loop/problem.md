# The Loop: What AI Labs Actually Test

An interviewer asks: **“If we double the length of a prompt, does the model need twice as much memory?”**

Before reaching for a formula, ask what we’re counting. The model’s weights stay the same. The stored notes it keeps about previous tokens grow with the prompt. Suppose the weights take 6 GB and the notes take 1 GB. Doubling the prompt doubles the notes to 2 GB. Counting just those two items, we go from **7 GB to 8 GB**, not 14.

Those notes are called the **key–value cache**. You’ll learn how to calculate its size in module 25. For now, notice the interview skill you just practiced: name what changes, hold the rest fixed, and test the claim with small numbers.

## Where to start

You’ll need basic Python and some familiarity with training a model. You can refresh the math as you go.

- **Rusty on notation?** Start with the two-example calculation in module 2. If probability is the sticking point, jump to the coin flips in module 35. Neither requires running code.
- **Preparing for a coding screen?** Try module 3 with notes first. Then close your notes and explain how you know the gradients are right.
- **Preparing for a research discussion?** Take one project to module 41. Practice explaining what you measured and what else could explain the result.

An interview **loop** is the set of conversations and exercises a company uses to make a hiring decision. The job description and recruiter are your best guides to which parts of this course to prioritize.

## What the loop looks like

Here’s one possible sequence. The six branches are formats you might encounter, not six required interviews.

```mermaid
flowchart LR
  A["Referral or<br/>cold application"] --> B["Recruiter screen<br/>20-30 min"]
  B --> C["Technical phone screen<br/>ML coding or general coding"]
  C --> D["Onsite / virtual loop"]
  D --> E1["ML coding"]
  D --> E2["General coding"]
  D --> E3["Technical discussion"]
  D --> E4["Research discussion<br/>or job talk"]
  D --> E5["Math"]
  D --> E6["Behavioral"]
  E1 & E2 & E3 & E4 & E5 & E6 --> F["Debrief<br/>and team match"]
  F --> G["Offer and<br/>negotiation"]
```

A Research Engineer role might emphasize coding and systems. A Research Scientist role might include a talk about your work. Member of Technical Staff (MTS) can mean either. Ask the recruiter: “Which rounds involve live coding? What tools can I use? Should I prepare a talk?”

## The six formats

| Format | Practice question | Modules |
|---|---|---|
| ML coding | How would you test that a transformer cannot see future tokens? | 3, 7–10, 16, 18, 26, 30, 33 |
| General coding | How do you find the largest ten items without sorting everything? | 39–40 |
| Technical discussion | What sets the memory limit when serving a model? | 13–28, 43 |
| Research discussion | What evidence would change your conclusion? | 41 |
| Math | How long do you expect to wait for two heads in a row? | 35–38 |
| Behavioral | When did a teammate change your mind? | 42 |

## What "prepared" actually means

Try these three checks on the opening question:

1. **Can you implement it?** Write a function that takes the fixed memory, the starting cache size and a length multiplier. Check that a multiplier of one returns 7 GB.
2. **Can you defend the estimate?** Explain why only the 1 GB changes. Name something we ignored, such as temporary memory used while processing the prompt.
3. **Can you adapt it?** Suppose two requests share one copy of the weights but each needs its own 2 GB cache. Predict the total before reading on.

**Check:** It’s 10 GB: 6 GB once, plus 2 GB twice. If you got 16 GB, you counted the weights twice. That’s the sort of assumption worth saying out loud.

## An eight-week plan

This assumes ~12 hours a week around a job. Compress or stretch it, but keep the
ordering: the transformer work is load-bearing for everything after it.

| Week | Focus | Modules |
|---|---|---|
| 1 | Fundamentals + backprop by hand | 1–5 |
| 2 | The transformer, implemented | 6–9 |
| 3 | The transformer, debugged + accounting | 10–14 |
| 4 | Training dynamics and precision | 15–20 |
| 5 | Scaling, parallelism, inference | 21–28 |
| 6 | Post-training, tokenization, data | 29–34 |
| 7 | Math and general coding | 35–40 |
| 8 | Research pitch, behavioral, mocks | 41–45 |

Two habits that matter more than the schedule:

- **Review daily.** Ten minutes on the [Review](/review) page every morning.
  The decks in this course are built so that a fact you learn in week 2 is still
  loaded in week 8. Cramming does not survive an eight-week search.
- **Log every interview.** Immediately afterward, write down every question you
  were asked and every place you stumbled. That log is the best study guide you
  will ever have, because it is calibrated to the actual companies you are
  talking to.

## Sequencing your companies

The standard advice is to warm up on lower-priority companies and time the
finals so offers land together. That is roughly right, with three amendments
worth knowing before you build a schedule:

- **Stamina is finite.** A loop is genuinely draining. Burning six of them as
  "practice" and arriving exhausted at the one you care about is a real failure
  mode.
- **Headcount beats preparation.** Whether a team is actively hiring matters
  more than whether you studied an extra week. Friends and recruiters are the
  only source for this; ask.
- **Deadlines flex more than you think.** Recruiters know you have other
  processes running. Exploding offers exist but are the exception — find out
  which companies have that reputation before you sequence around them.

## How to use this course

- **Reading modules** are the spine. Read them properly; they are written at
  interview depth, not blog depth.
- **Coding modules** run real PyTorch on CPU and check their own correctness.
  Do them with autocomplete off and a timer running.
- **Flashcard decks** feed the [Review](/review) queue. Do a deck once when you
  reach it, then let the scheduler handle it.
- **Drills** build arithmetic speed. Estimating a KV cache in your head is a
  skill, and it is trainable.
- **Quizzes and the final test** are checkpoints, not grades. A missed question
  is a signal about what to reread.
