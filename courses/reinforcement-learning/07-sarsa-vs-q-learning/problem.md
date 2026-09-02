# SARSA vs Q-Learning: The Cliff

The most famous controlled experiment in classical RL, from Sutton & Barto's chapter 6. A 4×12 grid; the bottom row between start and goal is a cliff worth −100. Two agents learn it with *identical* behaviour (epsilon-greedy, $\varepsilon = 0.1$, never decayed), identical step size, identical everything — except one term in the TD target:

$$
\text{Q-learning: } r + \gamma \max_{a'} Q(s', a') \qquad\qquad
\text{SARSA: } r + \gamma Q(s', a')
$$

where SARSA's $a'$ is the action the epsilon-greedy behaviour *actually takes next*. That's the entire difference — and it produces two visibly different personalities.

## What to implement

One function: `sarsa_update`. Q-learning ships pre-built above it for comparison; your job is the one-line substitution and the terminal mask. A unit check feeds a case where the taken action and the best action differ and asserts your target used the taken one.

## What should happen, and why

Q-learning's max asks "what's this state worth to a *perfect* me?" — so the cliff-edge row looks fine (a perfect agent never steps off), and its greedy route is the optimal 13-step path hugging the edge.

SARSA's target asks "what's this state worth to the me *that actually exists*?" — an agent that trips 10% of the time. Standing beside a cliff while occasionally acting at random is genuinely expensive, and SARSA's values price it in. Its greedy route swings up and around, longer but safe.

The paradox that makes this module worth an hour: **while learning is still on, the "worse" policy earns more.** Q-learning keeps walking its optimal edge and keeps falling off it — epsilon guarantees it. Check the online return curves: SARSA's sits meaningfully above Q-learning's for the whole run.

![Smoothed online return per episode on the cliff walk, averaged over 60 independent trainings of each agent. Both curves rise steeply over the first hundred episodes, then SARSA settles around minus 25 while Q-learning settles around minus 40, with a dotted line at minus 13 marking the optimal route's return that neither reaches while epsilon stays on.](/courses/reinforcement-learning/07-cliff-online.svg)

That figure is the textbook result (Sutton & Barto, example 6.6), re-run with this lab's exact environment and averaged over 60 seeds — your own single-seed run in the Lab tab will be a noisier version of the same two curves.

## Watch it in the Lab tab

- The **two online return curves** are the headline. Q-learning's is permanently gashed by −100 spikes (the smoothed line sits lower); SARSA's is calmer and higher.
- **Snapshots** alternate between the two agents — scrub between "Q-learning · episode 800" and "SARSA · episode 800" and compare the value of the cliff-edge row: fine under Q-learning, poisoned under SARSA. Same world, different question asked of it.
- The two **recorded routes** at the end are the money shot: 13 steps along the edge versus the detour around the top.
- The **playground** loads the Q-learning table — drop the daredevil anywhere and it beelines for the edge.

## Rules of engagement

Before running, predict: if you dropped $\varepsilon$ to 0.01, which agent's greedy route changes, and in which direction? Write your answer down, then test it after the checks pass (change `EPSILON`, Run, compare routes). This experiment has a definite answer and most people get it half right.
