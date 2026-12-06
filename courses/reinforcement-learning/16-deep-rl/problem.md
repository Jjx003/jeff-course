# Deep RL: When the Table Becomes a Network

Everything in this course fit in a table you could heatmap. That was a teaching choice, not a limit of the ideas — and this appendix is about what happens when the choice is taken away. Atari frames, robot joint angles, Go positions: state spaces where you will never see the same state twice, so a table has nothing to average.

The fix is the same one the rest of machine learning uses: replace the table with a **function approximator**. $Q(s, a)$ becomes $Q_\phi(s, a)$, a network; the update becomes a gradient step toward the same TD target. One substitution — and it breaks things in a way worth understanding before it un-breaks.

## The deadly triad, finally in the open

Module 6 name-dropped it; here is the actual mechanism.

> **Definition (the deadly triad):** *Function approximation* (updates generalize across states), *bootstrapping* (targets contain your own estimates), and *off-policy training* (the data distribution doesn't match the policy being evaluated). Any two are safe. All three together can make value estimates diverge — not drift, *diverge*, provably and in practice.

> **Intuition:** With a table, updating $Q(s,a)$ touches one cell; the target $\max Q(s')$ sits in a *different* cell that stays put. With a network, updating $Q_\phi(s,a)$ moves *every* similar state — including $s'$, which is usually very similar to $s$. So the update chases a target that its own gradient step just moved, which moves the next target further, which... Off-policy data removes the last safety net, because the states being dragged around aren't even the ones being visited and corrected. It is a dog chasing a tail that grows.

Baird's counterexample (1995) exhibits this with a seven-state MDP and linear features — divergence needs nothing exotic. Which makes it remarkable that the field's breakthrough system was built on all three legs of the triad, plus pixels.

## DQN: two patches that made it work

DQN (Mnih et al., 2013/2015) trained a convolutional Q-network to play dozens of Atari games from raw frames, with the same architecture and hyperparameters across games. It is module 6's algorithm — epsilon-greedy behaviour, TD targets with a max — plus two stabilizers aimed squarely at the triad (experience replay, an older idea from Lin in 1992, was in the 2013 version; the target network arrived with the 2015 Nature paper):

> **Key idea:** *Experience replay* stores transitions in a buffer and trains on random minibatches from it, breaking the correlation between consecutive samples and reusing data (legal because Q-learning is off-policy — module 7's lesson, cashed in). A *target network* — a frozen, periodically-updated copy $Q_{\phi^-}$ — supplies the bootstrapped $\max_a Q_{\phi^-}(s', a)$, so the target stops moving between updates. Replay tames the data; the target network tames the tail-chasing.

![Module 6's Q-learning loop redrawn with DQN's two patches highlighted. Top row: the environment, one step at a time, feeds a replay buffer, which is sampled into a random decorrelated minibatch. Down the right and along the bottom row: the TD target computed by a frozen copy of the network, then a gradient step on the squared TD error, then the online network, which acts epsilon-greedily back in the environment. A dashed line copies the online weights into the frozen target every C steps.](/courses/reinforcement-learning/16-dqn.svg)

Neither patch is a theorem; both are engineering answers to the triad's mechanism, and both remain standard in value-based deep RL — though recent work (PQN, 2024) shows that normalization layers plus many parallel environments can stand in for both. The refinements that followed — double Q-learning (the max over noisy estimates is biased upward, so decouple *choosing* the argmax from *evaluating* it), dueling heads, prioritized replay, distributional values — are each one sentence of idea; the canon paper "Rainbow" (2018) stacks them and measures which mattered.

> **Pitfall:** The max operator's optimism bias exists in *your* module 6 table too — tabular Q-learning overestimates early, because $\max$ over noisy Q-values selects the noise. The table forgives this (estimates converge anyway); networks amplify it, which is why Double DQN was worth a paper. Same math, different amplifier.

## The policy-gradient side: REINFORCE grows up

Your CartPole estimator scales more gracefully — no max, no triad — but its two weaknesses compound at scale: sample hunger and step-size fragility. One bad policy update can collapse performance, and with a stochastic policy generating its own data, a collapsed policy collects collapsed data.

> **Key idea (PPO in one line):** Reuse each batch for several updates by importance-weighting with the ratio $\rho = \pi_\theta / \pi_{\text{old}}$, and *clip* $\rho$ to $[1-\epsilon, 1+\epsilon]$ inside the objective (here $\epsilon$ is a small constant such as 0.2, unrelated to epsilon-greedy's) so no single update can move the policy far from the one that collected the data. That's Proximal Policy Optimization (2017) — module 10's algorithm with a seatbelt, and the default workhorse from robot locomotion to RLHF.

Add a learned value network $V_\psi(s)$ as the baseline (an *actor-critic* — the two halves of this course, married) and generalized advantage estimation to interpolate the TD-vs-MC bias/variance dial from module 6, and you have essentially the full modern on-policy stack. Every component has a module number in this course.

## The AlphaGo arc: search as policy improvement

The most famous RL results of the 2010s came from combining learned values with *planning* — module 4's idea, revived inside module 6's setting.

- **AlphaGo** (2016) beat Lee Sedol using a policy network bootstrapped from human games and refined by self-play, plus a value network trained on self-play positions, to guide Monte Carlo tree search.
- **AlphaGo Zero and AlphaZero** (2017) dropped the human data: the network plays itself, the search plays *better* than the raw network, and the network is trained to imitate the search's improved choices. Self-play plus search-as-improvement, iterated, from random initialization to superhuman Go, chess, and shogi with one method.
- **MuZero** (2019) dropped the known rules: it learns a compact *model* of the environment's dynamics — not to predict pixels, but just enough to plan values and policies inside — and matches AlphaZero without being told how moves change the position. (It is still given the legal moves at the root of its search.)

AlphaZero's loop is policy iteration wearing a search engine. The tree search is the "improvement" step (it looks ahead and finds better moves than the current policy); the network update is the "evaluation" step (distill what search found back into fast intuition). The classical fact underneath is the **policy improvement theorem**: if a new policy acts greedily with respect to a one-step lookahead on the old policy's values, it is at least as good as the old policy in every state. Module 4's greedy arrows were exactly that step, applied to $V^*$. AlphaZero is that sentence with an 800-simulation tree search in place of a one-step lookahead, and a network for the leaves.

## Robots, briefly

Continuous control (torques, not button presses) pushed the field toward off-policy actor-critics (DDPG, TD3, SAC — SAC's twist is maximizing reward *plus policy entropy*, which keeps exploration alive the way your softmax did, but deliberately — later versions also tune the entropy weight automatically). The persistent obstacle is that real robots collect data at one real second per second, and breaking one costs more than a cliff-walk penalty. The standard answers — train in simulation, randomize the simulator's physics so reality looks like just another randomization (*domain randomization*), then transfer — carried locomotion and in-hand manipulation; the 2020s added internet-pretrained vision-language-action models trained largely by imitation, with RL increasingly used to fine-tune them from real-world experience. Sample efficiency, module 2's currency, is still the field's binding constraint.

## What survived the trip

Worth ending on, because it is the appendix's real content: everything load-bearing in this course crossed the scale barrier intact. TD targets and their terminal masks, off-policy vs on-policy and what each buys, the max's optimism, baselines and advantage estimates, exploration as a budget, evaluation-vs-improvement — the deep versions are these ideas plus gradient descent plus patches for the triad. What did *not* survive is the ability to look at the whole value function and see it, which is exactly what this course's Lab tabs were for. You have seen the things the field now mostly flies on instruments.
