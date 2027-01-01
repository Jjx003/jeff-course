# The Preparation Checklist

Work through this in writing, not in your head. Written answers are shorter, sharper, and retrievable under pressure.

**For your primary project:**

- [ ] One-sentence version, comprehensible to someone outside your subfield
- [ ] Two-minute pitch: problem, why hard, key idea, evidence, implication
- [ ] Ten-minute version with the one figure you would draw on a whiteboard
- [ ] Why this problem, in a way that shows taste rather than circumstance
- [ ] What surprised you — specific, and true
- [ ] The genuine weakness, and why you shipped anyway
- [ ] Three next directions, ranked, with reasons
- [ ] The three most likely "why didn't you try X" questions, and honest answers

**For each secondary project:** the one-sentence version and one interesting detail. That is enough.

**For the role:**

- [ ] What does this team actually work on? (Read their recent papers, not their careers page.)
- [ ] Which of your work is most relevant, and how do you frame it that way honestly?
- [ ] Two specific questions about their work that show you read it
- [ ] Your answer to "why here" that is not "you are a great lab"

# Framing Without Lying

The same work, framed for three roles:

> *Efficiency team:* "I worked on why tokenizer choice changes inference cost, and how much of the cross-lingual cost gap is recoverable."

> *Pretraining team:* "I worked on how tokenizer training data interacts with model training data, and what happens when they diverge."

> *Evaluation team:* "I built the measurement infrastructure for comparing tokenizers across languages, because the existing metrics did not capture what mattered."

All three can describe one body of work. None is a lie. Which one you lead with is a choice, and making it deliberately is part of the job.

# Traps

- **Talking for ten minutes without stopping.** Pitch, then pause. Let them steer.
- **"My advisor suggested it."** Even if true, it is not an answer to "why this problem".
- **A fake weakness.** "It could be bigger" tells them you will not be honest about your own work.
- **Defending a decision you no longer believe.** "In hindsight that reasoning was weaker than I thought" is a strong sentence.
- **Inventing a control you did not run.** They will keep pulling, and it is the one genuinely fatal move.
- **Not knowing what the team works on.** It is a two-hour investment and it changes the entire conversation.
- **A chronological CV walkthrough.** Give them the through-line; do not make them derive it.

# If You Do Not Have Papers

Substitute the hardest system you have built, and answer the same four questions:

- **Why this problem?** What was actually broken, and how did you know it mattered?
- **What surprised you?** The bottleneck that was not where you expected, the assumption that turned out to be load-bearing.
- **What is wrong with it?** The design decision you would reverse, and the constraint that forced it.
- **What next?** What you would build now, and what you learned that changed your view.

One more thing worth doing: bring a **number**. "It cut p99 latency from 1.2s to 340ms" or "it reduced training cost by 40%" makes the story concrete in exactly the way a paper's headline result does. Engineering stories fail in interviews mostly for lack of a measurable outcome, not for lack of difficulty.

# If You Ran the BPE Experiment

This goes with the optional tokenizer project in the problem tab.

**README, in this order:**

1. **Question and answer.** One sentence each, with the measured range across splits.
2. **Run it.** The exact command, Python version, expected output and running time on your machine.
3. **Data.** Sources, licences, file counts, and how to fetch the files or check their hashes.
4. **Method.** Training bytes, vocabulary size, split rule, and your prediction from before the run.
5. **Results.** All 15 rows as a CSV, plus one small table. Include results that surprised you.
6. **Limitations.** Start with the ones below, then add your own.
7. **Credit.** Say that it extends a course lab, which parts you wrote, and whether you used the reference solution or an AI assistant.

**Limitations to state:**

- It measures compression, not language-model quality. No model was trained.
- It covers two small collections, one training budget and one vocabulary size.
- The pre-tokenizer only groups unaccented `A-Z` letters into words, so the result may not carry over to other languages.
- The trainer is a teaching implementation, so its speed says nothing about production tokenizers.

**Questions to rehearse:**

- *Why match bytes rather than files?* File lengths differ, so equal file counts could give one tokenizer much more text.
- *Could the files be too similar?* Files from one book or repository share names and phrases. Holding out whole books or repositories is a harder test. Say whether you did it.
- *Does better compression mean a better model?* Not necessarily. Testing that means training matched models and comparing them per byte of text, because loss per token is not comparable across tokenizers.
- *What would change your mind?* For example, the gap disappearing at a larger budget or on new sources.
- *What next?* Pick one: vary the budget, vary the vocabulary, or add a third domain. Explain why it comes first.

**On a resume,** fill in the brackets only from your own output:

> Extended a from-scratch byte-level BPE tokenizer with a reproducible held-out comparison of prose, code and mixed training text. At equal training bytes and vocabulary size, domain-matched training changed held-out bytes per token by [range] relative to mismatched training, across five file splits.

Put it under "Projects", not "Publications" or "Research experience". Say "from-scratch" only if you wrote the BPE functions yourself; otherwise write "course-based". Avoid "novel", "state of the art" and "improved LLM performance", because the experiment shows none of them. A small or null difference is still a usable result: report it as it is.

# Further Reading

- [Notes on the Industry Job Search](https://alisawuffles.github.io/blog/job-search/) — the research-discussion and job-talk sections in particular.
- [You and Your Research](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html) — Hamming. Not interview advice, but the best thing ever written on what "taste" means, which is what this interview measures.
- [How to Give a Great Research Talk](https://www.microsoft.com/en-us/research/academic-program/give-great-research-talk/) — Simon Peyton Jones. Twenty minutes, and it will improve your job talk more than a week of rehearsal.
