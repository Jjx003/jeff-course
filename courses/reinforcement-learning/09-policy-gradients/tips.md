# How to Read This Before the Lab

**Memorize one identity, derive the rest.** Everything in this module unwinds from $\nabla p = p \nabla \log p$. If you can reproduce the trajectory derivation's cancellation step — *why* the transition probabilities drop out — the rest of the family tree is bookkeeping.

**Say the algorithm in one breath.** Before the lab, you should be able to produce: "sample trajectories; for each step, push up the log-probability of the action taken, scaled by the return that followed, minus a baseline; average; step." If any clause feels vague, reread that section — the lab's TODOs map to the clauses one-to-one.

**Get the sign intuition physical.** A negative-advantage action gets its probability pushed *down* — but nothing tells the policy what to do *instead*; the probability mass just flows to whatever else the softmax holds. Policy gradients never say "the answer was B"; they only say "less of that." This is why they need so many samples, and why the supervised-learning instinct of "show it the right answer" doesn't apply.

# A Self-Test Before the Lab

1. In the derivation, which terms of $\log p_\theta(\tau)$ have zero gradient, and why does that matter?
2. Why is scaling by returns-to-go $G_t$ lower variance than scaling by the whole-episode return $R(\tau)$?
3. Prove in two lines that subtracting a baseline doesn't bias the gradient.
4. What is $\nabla_z \log \operatorname{softmax}(z)[a]$?
5. In CartPole, all rewards are +1. Without a baseline, which actions get reinforced?

Answers 1–4 are in Theory; 5 is "all of them" — and if that answer surprises you, reread the baseline section, because it's the punchline of the whole module.

# Further Reading

- Williams (1992), "Simple statistical gradient-following algorithms for connectionist reinforcement learning" — the REINFORCE paper, where the name is spelled out as an acronym for the update rule's factors.
- Sutton & Barto, chapter 13 — the policy gradient theorem done with full rigor.
- Schulman et al. (2017), "Proximal Policy Optimization" — read *after* module 14, when the KL machinery will feel inevitable rather than arbitrary.
