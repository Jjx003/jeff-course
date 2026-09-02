# How to Read This Appendix

**One frontier per sitting.** These three research programs (world models, offline RL, exploration) each deserve an evening, not a skim; the reading gives you the skeleton and the theory tab one load-bearing mechanism each. If you retain a single mechanism per program — compounding model error, offline max-inflation, the epistemic/aleatoric split — you can reconstruct the rest of each literature's design space from first principles.

**Reuse the leash lens.** Three separate frontiers landed on the same principle: stay near the distribution your knowledge came from, and pay for divergence only with evidence (KL to reference; conservatism toward the dataset; imagining only where the ensemble agrees). When a new 2026 method crosses your feed, asking "what is its reference distribution, and what prices the drift?" will parse a surprising fraction of it.

**If you build one thing from this appendix**, make it offline Q-learning on your own module 6 lab: record 500 episodes from a mediocre policy to a file, train a fresh Q-table on only those transitions, and watch the greedy policy's evaluation crater exactly as the theory tab's derivation predicts. Then add a naive conservatism penalty and watch it recover. The Lab tab makes both failures visible; the whole experiment is an afternoon and turns this appendix's core warning into something you have personally caused.

# A Self-Test

1. Why does the max operator, harmless online, poison offline Q-learning? Which inequality carries the argument?
2. Where does the $(1-\gamma)^{-2}$ in the model-error bound come from, and which two design tricks attack which factor?
3. What distinguishes a sound curiosity bonus from one that gets caught by a noisy TV?
4. Name the three costumes the "stay near your data" principle wears in this appendix.
5. Which open problem from the closing list does *your* likely next project run into first — and what would its reward be silent about?

# Further Reading

- Hafner et al. (2023), "DreamerV3" — one world-model agent, 150+ tasks; the diamond result.
- Levine et al. (2020), "Offline RL: Tutorial, Review, and Perspectives" — the field's map, still the right entry point.
- Kumar et al. (2020), "Conservative Q-Learning" — the inflation fix, cleanly argued.
- Ecoffet et al. (2021), "Go-Explore" (Nature version) — remember-and-return exploration; Montezuma falls.
- Burda et al. (2018), "Random Network Distillation" — the fixed-target curiosity trick.
- Sutton & Barto, 2nd ed., and Spinning Up in Deep RL (OpenAI) — the two canonical after-this-course paths: the book for foundations you now have running code for, Spinning Up for the engineered deep-RL stack.
