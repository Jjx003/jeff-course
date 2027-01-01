# Pick Your Target and Make Your Case

An interviewer asks: **“If we double the length of a prompt, does the model need twice as much memory?”**

Before reaching for a formula, ask what we’re counting. The model’s weights stay the same. The stored notes it keeps about previous tokens, called the **key–value cache**, grow with the prompt. If the weights take 6 GB and the cache takes 1 GB, doubling the prompt takes us from **7 GB to 8 GB**, not 14.

You’ll calculate cache sizes in module 17. For now, notice the habit: say what changes, hold the rest fixed, and check with small numbers. Describing your own work takes the same care.

By the end of this session you’ll have three things in one document:

1. A shortlist of three roles, with evidence and a gap for each.
2. One resume bullet you can defend.
3. A 30-second pitch for a recruiter call.

## 1. Shortlist three roles (10 minutes)

Titles overlap between companies. “Member of Technical Staff” can mean research, engineering or both, so sort postings by the work they describe.

| If the posting mostly asks you to... | Likely emphasis | Your route below |
|---|---|---|
| Choose questions, design experiments, publish or present | Research discussion, experiment design, perhaps a talk | Researcher |
| Build training, evaluation or serving systems | Coding, debugging, systems discussion | Engineer |
| Do both | Ask the recruiter which rounds carry each part | Start with your weaker side |

Open three current postings. Copy one requirement from each, word for word, then fill in a row. Here’s a made-up example:

| Role | Requirement | My evidence | Gap to practice |
|---|---|---|---|
| Research engineer, evaluations | “Build reliable evaluation pipelines” | Rebuilt my team’s nightly evaluation job | Writing attention without notes |

**Your turn:** Make three rows. If you can’t name evidence for a role’s main requirement, mark it as a stretch or swap it. Keep at least one role where your evidence is already strong.

## 2. Rewrite one resume bullet (10 minutes)

Here’s a bullet from a fictional candidate, Maya:

> **Before:** Worked on improving LLM evaluation infrastructure using Python and PyTorch.

What did Maya do? Did it help? We can’t tell. She checks her pull requests and job logs, then rewrites it:

> **After:** Cut median nightly evaluation time from 90 to 35 minutes by batching prompts of similar length; matched the old pipeline’s scores on a 2,000-example check.

Now we have a result, a method, and a check that speed didn’t change the answers. Each part also invites a question Maya can answer: How many runs? Why group by length? What counts as a match?

**Your turn:** Choose one project and write these four notes before the bullet:

- **Mine:** the part I personally did
- **Changed:** what was different afterward
- **Evidence:** the log, plot, pull request or user that shows it
- **Limit:** what I didn’t test, or what someone else did

Then write: **[result] by [what I did]; [how I checked it].**

No metric? Use a fact you can verify: “Found a label leak affecting two benchmark tasks; added a test that blocks it.” Don’t estimate a number just to have one. Leave out confidential details, too.

## 3. Say it in 30 seconds (10 minutes)

A recruiter needs to know what you do, why to believe it, and what you want. Maya’s first try:

> **Before:** “I’m passionate about AI and I’ve done a lot of things across the stack, so I’m open to anything.”

Her second:

> **After:** “I’m a machine learning engineer working on model evaluation. Most recently, I cut our nightly evaluation run from 90 minutes to 35 and checked that the scores still matched. I’m looking for a research engineering role where I can build the tools researchers use to compare models. Your evaluations role looks close to that. Could you tell me what the team needs most, and which interview rounds involve live coding?”

**Your turn:** Write four short parts: what you do, one piece of evidence, the work you want, and a question. Record it once without reading. If it runs past 35 seconds, cut background before you cut evidence.

## Check your work

- Could a friend tell which shortlisted role the pitch is for?
- Can you answer “What was your part?” and “How do you know?” about the bullet?
- Does every number have a source you could find again?

If any answer is no, fix that line now. Keep the document: the project returns in module 19 and the story in module 20.

## Your six-week plan

The 22 core modules total about 19½ hours before retries. Budget about five hours a week for six weeks, including practice and review. The suggestions below deliberately interleave lessons: return to a skill after a few days and try it without notes. The progress bar follows the numbered core, whichever order you choose. If your interview is sooner, do weeks 1 and 2, then go straight to the formats your recruiter names. Take longer if you need to; finishing a smaller piece beats skimming the next one.

**Weeks 1 and 2 are the same for everyone:**

| Week | Learn and code | Math | Project and stories | Finish with |
|---|---|---|---|---|
| 1 | Modules 2–3; start general coding in 6 | One probability problem from 23–25 | This session; draft a two-minute project story from 19 | Shortlist, bullet, pitch, one solved coding problem |
| 2 | Modules 4–5; continue 6–7 | Check one gradient by hand | Write one disagreement story from 20 | A checked backward pass and one recorded story |

**Then follow the route that matches your shortlist:**

| Week | Researcher | Engineer |
|---|---|---|
| 3 | Start 8–13; write one experiment that could prove your project claim wrong | Start 8–13; one timed general coding problem |
| 4 | Finish 8–13; answer three follow-ups on your project | Finish 8–13; explain one bug and how you found it |
| 5 | 14–18, spending most time on training and data evaluation; one math problem | 14–18, spending most time on memory, precision and inference; one timed coding problem |
| 6 | 19–22; add a five-minute project talk | 19–22; repeat the cold coding task from a blank file |

Modules 8–13 are the largest block. If you’re new to PyTorch, give them an extra week.

**Add optional work only when a posting or recruiter points to it:**

| You see... | Add |
|---|---|
| A math round | 23–25 |
| Training or numerical stability work | 26–29 |
| Large training runs or distributed systems | 30–32 |
| Inference or serving | 33–34 |
| Post-training or tokenizers | 35–37 |
| A specialist topic in the posting | The matching deep dive in 49–52 |

Use the flashcards in 38–46 for topics you’ve already studied. The recall test in 47 also covers optional topics. To check interview performance, repeat [the live mock](/tracks/ai-lab-interviews/problems/live-interview) with the other case after at least two days. Open module 48 when an offer looks possible.

**Before you leave:** put your first two sessions on a calendar. Next, take the short notation check in module 2.
