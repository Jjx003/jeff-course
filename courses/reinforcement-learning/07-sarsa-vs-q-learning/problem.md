# SARSA vs Q-Learning: The Cliff

A famous controlled experiment in classical RL, from Sutton & Barto's chapter 6. A 4×12 grid; the bottom row between start and goal is a cliff worth −100. Two agents learn it with *identical* behaviour (epsilon-greedy, $\varepsilon = 0.1$, never decayed), identical step size, identical everything — except one term in the TD target:

$$
\text{Q-learning: } r + \gamma \max_{a'} Q(s', a') \qquad\qquad
\text{SARSA: } r + \gamma Q(s', a')
$$

where SARSA's $a'$ is the action the epsilon-greedy behaviour *actually takes next*. That's the entire difference — and it produces two visibly different personalities.

It helps to see all three backups from the course so far side by side. They are one computation with two knobs: where the next state comes from, and which next action gets to speak for it.

![Three rows, one per algorithm, each a pipeline of three boxes. Value iteration: every next state weighted by the model, then the best next action, then assign. Q-learning: one sampled next state, then the best next action, then nudge Q toward the target by step size alpha. SARSA: one sampled next state, then the action epsilon-greedy actually takes, then the same nudge. Only the highlighted boxes differ between rows.](/courses/reinforcement-learning/07-three-backups.svg)

The name comes from the five things one update needs: **S**tate, **A**ction, **R**eward, next **S**tate, next **A**ction. Q-learning needs only the first four, because it never asks what you will actually do next — which is exactly what makes it **off-policy** (it learns about the greedy policy while behaving epsilon-greedily) and SARSA **on-policy** (it learns about the policy it is actually running).

By the end of this module you will be able to say, for any value-based method, which policy its values describe — the question that decides whether an agent is safe to deploy while it is still exploring.

## What to implement

One function: `sarsa_update`. Q-learning ships pre-built above it for comparison; your job is the one-line substitution and the terminal mask. A unit check feeds a case where the taken action and the best action differ and asserts your target used the taken one.

## What should happen, and why

Q-learning's max asks "what's this state worth to a *perfect* me?" — so the cliff-edge row looks fine (a perfect agent never steps off), and its greedy route is the optimal 13-step path hugging the edge.

SARSA's target asks "what's this state worth to the me *that actually exists*?" — an agent that trips 10% of the time. Standing beside a cliff while occasionally acting at random is genuinely expensive, and SARSA's values price it in. Its greedy route swings up and around, longer but safe.

The paradox that makes this module worth an hour: **while learning is still on, the "worse" policy earns more.** Q-learning keeps walking its optimal edge and keeps falling off it — epsilon guarantees it. Check the online return curves: for the first few dozen episodes both agents are flailing and the curves overlap, but once they have learned a route, SARSA's sits meaningfully above Q-learning's for the rest of the run.

![Smoothed online return per episode on the cliff walk, averaged over 60 independent trainings of each agent. Both curves rise steeply over the first hundred episodes, then SARSA settles around minus 25 while Q-learning settles around minus 40, with a dotted line at minus 13 marking the optimal route's return that neither reaches while epsilon stays on.](/courses/reinforcement-learning/07-cliff-online.svg)

That figure is the textbook result (Sutton & Barto, example 6.6), re-run with this lab's exact environment and averaged over 60 seeds — your own single-seed run in the Lab tab will be a noisier version of the same two curves.

## Watch it in the Lab tab

- The **two online return curves** are the headline. Q-learning's is permanently gashed by −100 spikes (the smoothed line sits lower); SARSA's is calmer and higher.
- **Snapshots** alternate between the two agents — scrub between "Q-learning · episode 800" and "SARSA · episode 800" and compare the value of the cliff-edge row: fine under Q-learning, poisoned under SARSA. Same world, different question asked of it.
- The two **recorded routes** at the end are the money shot: 13 steps along the edge versus the detour around the top.
- The **playground** loads the Q-learning table — drop the daredevil on the middle or right of the board and it heads straight for the edge. Then drop it in the top-left corner: it bumps the wall until the step cap, because that corner was almost never visited and its values were never corrected. Module 6's lesson again: knowledge lives only where experience went.

## Rules of engagement

**Predict before you experiment:** if you dropped $\varepsilon$ to 0.01, which agent's greedy route changes, and in which direction? Write your answer down, then test it after the checks pass (change `EPSILON`, Run, compare routes). Most people get it half right.

> **Answer:** Only SARSA's can change, and it moves *toward* the edge. Q-learning's target never mentions $\varepsilon$ — the max asks about a perfect future self no matter how the agent behaves — so its greedy route is the same 13-step edge path at any exploration rate. SARSA prices in its own randomness, and at $\varepsilon = 0.01$ standing beside the cliff has become much cheaper. At the lab's seed its route tightens from the top-row detour (row 0, 17 steps) to row 1, the second row from the top (15 steps). It never reaches the edge row itself: ten edge steps at a 0.25% fall rate still cost about 2.5 in expectation, more than row 1's 2 extra steps. Across ten seeds, the lab's among them, the route tightened to 15 steps in six and stayed at 17 in four, because with less exploration SARSA also learns more slowly and 800 episodes is not always enough to find the tighter route. The half most people get wrong is predicting that Q-learning's route changes too.
