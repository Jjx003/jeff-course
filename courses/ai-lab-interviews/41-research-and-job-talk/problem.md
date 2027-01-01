# Research Discussion and the Job Talk

A research discussion asks you to explain the reasoning behind your work, not only its results. Four questions are especially useful to prepare:

- Why did you choose *this* problem?
- What did you believe before, and what do you believe now?
- What would you do differently?
- What would you do next?

The same questions suit a paper, an internal system, or a substantial personal project.

## If you do not have publications

This module still applies, and the format is friendlier than people expect. The question becomes *"tell me about the hardest technical thing you have built"*, and the same four questions follow.

Describe a decision you made, the alternatives you rejected, the evidence that settled it, and what you would change.

## Worked example: answering "how do you know?"

Suppose you added a cache to a service and p99 latency (the time that 99% of requests beat) fell from 1.2 s to 340 ms. The interviewer asks, *"How do you know the cache caused that?"*

1. **State the observation.** Latency fell by about 72% after the release.
2. **Name another explanation.** Traffic may also have fallen that week.
3. **Say what you checked.** "We replayed the same requests at the same rate, with the cache on and off. Most of the improvement remained."
4. **State the limit.** "The replay used one region, so I would not claim the same gain elsewhere."

If you never ran the replay, change step 3: "We did not separate those causes. I would replay a fixed set of requests with the cache on and off." That answer is honest and still shows how you reason. The numbers here are invented; use only results and checks from your own work.

To practise, write one claim from your project, one rival explanation, and the evidence that separates them. Then explain it aloud to someone who will ask follow-ups. Reading the example is not a substitute for that exchange.

## Choosing where to start

Your interviewer may have had little time to read your CV. Use the first two minutes to explain what you work on and why it is relevant to this role.

The same work can honestly be introduced as "efficiency of language models", "how tokenization affects downstream behavior", or "building evaluation infrastructure". Lead with the part closest to the team's work, and keep the facts the same in every version.

## What gets asked

- Tell me about a project you are proud of. (Expect 10–30 minutes on it.)
- Why did you work on this rather than something else?
- What was the hardest part? What surprised you?
- What is the weakness of this work?
- If you had six more months, what would you do?
- I see you also worked on X — tell me about that.
- What do you want to work on next, and why here?
