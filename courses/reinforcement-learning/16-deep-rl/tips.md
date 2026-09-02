# How to Read This Appendix

**Map everything back to a module number.** Every deep-RL idea in this reading is a course idea plus scale: replay is legal because of module 7's off-policy lesson, PPO is module 10 with a seatbelt, AlphaZero is module 4's policy iteration with search as the improvement step. If you meet a claim you can't map back, stop and find the mapping — that's the exercise this appendix actually is.

**Don't reimplement DQN as your next step.** The standard trap after a course like this is three weeks fighting replay-buffer hyperparameters. If you want to *build* next, better returns on effort: (1) extend a course lab — Expected SARSA, optimistic initialization, a 2-step TD target — where the Lab tab still shows you everything; (2) CleanRL's single-file implementations, *read* before run; (3) a tiny AlphaZero for tic-tac-toe or Connect-4, which is genuinely doable and teaches the search-improvement loop physically.

**Calibrate your skepticism.** Deep RL results are notoriously seed-sensitive; "our method beats baseline" plots with three seeds and no variance bands deserve the same eyebrow you'd raise at a bandit conclusion drawn from five pulls. The field knows this (see Henderson et al., "Deep RL That Matters") — knowing it too is part of literacy.

# A Self-Test

1. Name the three legs of the deadly triad and which one a target network weakens.
2. Why is experience replay illegal for SARSA but fine for Q-learning?
3. What computes the "improvement" step in AlphaZero's policy iteration, and what computes "evaluation"?
4. PPO clips the importance ratio. What failure of plain multi-step REINFORCE reuse is that preventing?
5. MuZero's model is not trained to predict future observations. What is it trained to predict, and why is that enough?

# Further Reading

- Mnih et al. (2015), "Human-level control through deep RL" — the DQN Nature paper; readable, and the ablations are the argument.
- Silver et al. (2018), "AlphaZero" — one method, three games; the cleanest statement of search-as-improvement.
- Schrittwieser et al. (2020), "MuZero" — planning with a learned model.
- Hessel et al. (2018), "Rainbow" — which DQN refinements actually mattered.
- CleanRL (github.com/vwxyzjn/cleanrl) — single-file, benchmarked implementations; the best bridge from this course's labs to real systems.
