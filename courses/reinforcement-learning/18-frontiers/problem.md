# Frontiers: World Models, Offline RL, Open Problems

Two appendices ago the table became a network; one ago the environment became a language. This last reading walks the rest of the map — the research programs that don't fit either story — and ends where a course honestly should: at the problems your toolkit walks straight into and cannot yet solve.

## Learning inside a dream: model-based RL and world models

Module 4 was the only module that *knew* its environment — and it solved the world in half a second, no episodes needed. Everything after paid for model-freedom in samples. Model-based RL tries to have both: **learn** the model from experience, then plan or train inside it.

> **Key idea:** A world model turns real experience into a *simulator*, and simulators make experience nearly free. The Dreamer line of agents learns a compact latent dynamics model and trains its actor-critic almost entirely on imagined rollouts inside it — real steps are spent learning the dream, cheap dreamed steps are spent learning the behaviour. DreamerV3 (2023) ran one configuration across 150+ tasks and, famously, mined diamonds in Minecraft from scratch — sample efficiency as the headline, exactly the currency model-free methods keep overpaying.

The catch has a name you can feel from module 6: **compounding model error**. A rollout inside a slightly-wrong model drifts further from reality with every imagined step, and an RL optimizer — module 14 taught you this instinct — will happily *seek out* the model's errors if they look like reward. Practical systems keep imagined horizons short, ensemble the model to know where it's unsure, or (MuZero's answer, appendix 16) learn only the slice of dynamics that planning actually consumes. The 2024–26 twist is scale: video-trained "foundation world models" (the Genie line and its successors) generate playable environments from pixels, pointing at a future where the *simulator itself* is pretrained the way policies now are.

## Learning from the logs: offline RL

Every lab in this course could act. Now delete that: you get a fixed dataset of someone else's episodes — hospital records, driving logs, last year's recommender traffic — and may never try anything. This is **offline RL**, and it is not just "off-policy with no new data."

> **Pitfall:** Run module 6's Q-learning on a fixed dataset and the max betrays you. $\max_{a'} Q(s', a')$ ranges over *all* actions — including ones the dataset never shows — and for those, $Q$ is an uncorrected guess that the max gleefully selects wherever it happens to guess high. In online RL the agent would try the action, be disappointed, and fix the estimate; offline, the error is never corrected, value estimates inflate, and the "learned" policy confidently recommends actions nobody ever took. Optimism, module 2's engine of exploration, becomes pure poison the moment you cannot explore.

The field's fixes all price the same quantity — distance from the data: penalize Q on out-of-distribution actions (conservative Q-learning), constrain the policy toward the behaviour that generated the logs, or bypass values entirely and treat "return-conditioned action prediction" as sequence modeling (Decision Transformer — a language model over trajectories, a bridge you are well placed to appreciate). Notice the shape: *stay close to the distribution that your knowledge came from, spend divergence only where evidence supports it*. That is the KL leash's logic, third appearance, in a third costume.

## Exploration as a research problem

Epsilon and softmax noise explored by dithering. That works when reward is dense-ish; it fails absolutely in environments like Montezuma's Revenge, where random flailing meets its first reward after hundreds of coordinated steps. Research exploration builds **directed curiosity**: intrinsic rewards for novelty (prediction error of a random-network distillation target; count-based bonuses — UCB's optimism generalized past tables), or explicit "go somewhere new, then explore from there" machinery (Go-Explore, which cracked Montezuma by remembering and returning to frontier states). The open problem is that intrinsic rewards are proxies too — module 14 applies — and agents happily discover "noisy TVs": novelty sources that are unpredictable forever and informative never.

## Many agents, and the strangeness of self-play

Two-player zero-sum self-play (appendix 16) is the tame case: well-defined optimum, opponent as curriculum. General multi-agent RL is stranger — every agent's learning makes the environment non-stationary for every other, breaking module 1's quiet assumption that the world holds still while you learn about it. Yet self-play at scale produced some of RL's most striking results — Dota and StarCraft agents (AlphaStar after imitation pretraining on human replays), emergent tool use in OpenAI's hide-and-seek — and its economic descendants (auction design, traffic, negotiation between LLM agents) are where "multi-agent" quietly becomes "the deployed internet."

## The open problems your toolkit points at

> **Key idea:** Most of what remains hard in RL is one of this course's ideas, refusing to scale gracefully: *credit assignment* over hours-long agentic episodes (module 1's problem, ×10⁴ in horizon); *reward specification* for goals no checker can check (module 14's problem, minus the leash's reference); *exploration* when novelty itself is a proxy; *stability* when everything is a moving target trained on its own output; *sample efficiency* against physical time; *evaluation* when policies alter the world that grades them. The course gave you the smallest system in which each of these is visible. The field is the largest.

Add the 2026-shaped ones: continual learning (an agent that trains forever without forgetting or drifting — the leash generalized to a lifetime), verifiable rewards for the unverifiable (who grades an agent's judgment calls?), and the safety program that module 14 opened — because "the optimizer found a corner of the reward you didn't mean" stops being a cute lab demo at exactly the moment the agent's actions are real.

## Where to go from here

You leave this course with something specific: you have *implemented* the estimator family that trains frontier models, *watched* every classical failure mode happen in front of you, and own a Lab tab where new ideas cost an afternoon. The canonical next steps — Sutton & Barto cover-to-cover (you have met most of it; now read it with running code in your head), Spinning Up's curated path into deep RL, one reproduced paper — are listed in Tips. The better instruction is one sentence: keep the habit this course tried to install, of never believing a training curve you cannot explain mechanism-by-mechanism. That habit is rarer than any algorithm in this book, and it is the transferable thing.
