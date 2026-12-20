# Volume 9: Reinforcement Learning: Learning by Doing

*Agents, rewards, and the road from tic-tac-toe to AlphaGo.*
Prerequisites: Vols 3 and 5 (and Vols 1, 2 and 4). Accent `0E6251`.

**Status:** all eight chapters and their solutions are written,
chapter-edited and volume-edited. Nothing is committed.

**Build** (`bash ../shared/build.sh` → `main.pdf`): clean. No errors, no
undefined or multiply defined references, no duplicate PDF destinations.
The largest overfull box is 5.2pt; none is above 10pt.

**Size:** 358 PDF pages: 11 front matter pages (title, preface i–iv, contents
v–vii, How to Read viii–x), 296 pages of main text (pp. 1–296) and 51 pages of
solutions (pp. 297–347).
**99 figures:** 98 in the chapters (12 / 13 / 12 / 12 / 12 / 12 / 12 / 13,
counting the three margin figures in Ch 3 and Ch 5) plus the preface roadmap.
64 figure scripts are in `figures/src/`; the rest of the figures are inline
TikZ. There are 77 exercises, each with a fully worked solution. The solutions
have one section per chapter, and each section is listed in the TOC.

## Front matter

- **Preface** (`chapters/00-preface.tex`, about 3.5 pages with its figure):
  what RL is and why it matters (Atari, robots, RLHF, reasoning models), what
  the reader needs, a guided tour of the chapters, a TikZ figure showing which
  chapters depend on which (with the shortest path to Vol 11), and what comes
  next (Vols 10 and 11). Ch 1's own map (Fig. 1.12) shows how the methods
  relate, so the preface figure covers reading order instead and does not
  repeat it.
- The shared *How to Read This Book*. The TOC shows chapters and sections
  only (tocdepth 1).

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Agents, Environments, and Rewards | 1–36 | Thorndike's Law of Effect leads to the agent–environment loop; why RL is not supervised learning; MDPs and the Markov property; returns and discounting; stochastic policies and J(π), estimated by Monte Carlo on a slippery-bridge gridworld and a thermostat; reward design and reward hacking; a map of the volume; Sutton & Barto. |
| 2 | Bandits and the Exploration Dilemma | 37–72 | Restaurants and slot machines; sample-average estimates and the greedy trap; regret and the Lai–Robbins bound; ε-greedy; Hoeffding derived and UCB1 with a proof sketch; Thompson sampling with Beta posteriors; A/B tests and bandits in production. |
| 3 | Planning with Bellman | 73–110 | Shortest routes worked backwards; v_π and q_π; the Bellman expectation equation derived and solved as a linear system; iterative evaluation as a contraction; policy improvement and policy iteration; v*, q* and value iteration; settles Ch 1's bridge question; Bellman, the curse of dimensionality, and GPI. |
| 4 | Learning from Experience: TD and Q-Learning | 111–147 | Live football win-probability forecasts; Monte Carlo prediction; TD(0) and the TD error; why bootstrapping converges; MC vs TD (random walk, batch TD); SARSA, Q-learning and Expected SARSA; cliff walking; maximisation bias; Watkins, TD-Gammon and dopamine. |
| 5 | Deep Q-Networks | 148–182 | Atari from pixels; function approximation and semi-gradient updates; the deadly triad, with counterexamples; the DQN recipe (replay, target network, Huber loss); overestimation and Double DQN; dueling networks; prioritised replay, n-step targets, Rainbow and later work. |
| 6 | Policy Gradients and Actor–Critic | 183–221 | Why a max is the wrong tool for continuous or stochastic policies; the policy-gradient theorem from the log-derivative trick; REINFORCE; baselines and the advantage; actor–critic, n-step returns and GAE; step-size danger, natural gradients and TRPO; PPO's clipped objective, leading to InstructGPT. |
| 7 | Search and Self-Play: AlphaGo to AlphaZero | 222–257 | Move 37; game trees, minimax, negamax and alpha–beta; Shannon to Deep Blue; Monte Carlo evaluation; MCTS and UCT (UCB1 applied at every node); AlphaGo's four-stage pipeline and PUCT; AlphaZero's self-play loop as policy iteration; MuZero planning with a learned model. |
| 8 | Models of the World | 258–296 | DQN's 38 days against a human's 2 hours; model-free vs model-based learning; Dyna and Dyna-Q+; how learned models fail (compounding error, exploitation) and ensembles; MPC and CEM; world models, Dreamer and latent planning; offline RL (distribution shift, CQL, IQL, off-policy evaluation); sim-to-real. |
| — | Solutions to the Exercises | 297–347 | One section per chapter. |

## Hand-offs (end of chapter → next bridge)

Each hand-off has been checked against the next chapter's bridge and opening.

- **Preface → 1:** "Let's start with a learner, a world, and a number." Ch 1 opens with the button-mashing game whose only feedback is a score.
- **1 → 2:** "remove the states, keep a single repeated choice … one you meet every time you pick a restaurant." Ch 2 bridge: "This chapter throws most of it away on purpose …". The opening is the Friday-night restaurant choice.
- **2 → 3:** "many states … Chapter 3 grants the agent a perfect model of the world and asks only how to plan with it." Ch 3 bridge: "many states, but a world whose rule book we know completely."
- **3 → 4:** "Planning needs the rule book. Next we take it away … keep the Bellman equations … replacing their expectations by samples." Ch 4 bridge: "keeps the Bellman equations but feeds them with experience instead of a model."
- **4 → 5:** "replace the table with a neural network … a 'deadly triad' … replay buffers and target networks." Ch 5 bridge says the same.
- **5 → 6:** "parametrise the policy itself, π_θ(a|s) … the advantage of Section 5.5 will be at the centre of it." Ch 6 bridge: "Every agent so far has learned values and then acted by taking a max …". §6.1 opens by recalling Ch 5's ending.
- **6 → 7:** "AlphaGo … policy network … value network … both guided a search." Ch 7 bridge: "watch AlphaGo marry it to the deep networks of Chapters 5–6."
- **7 → 8:** "MuZero's learned model was a means to an end … Chapter 8 makes the model the main character." Ch 8 bridge: "until MuZero learned just enough of them to search in … makes the model the main character."
- **8 → Vols 10/11:** Vol 10 supplies the generative models behind world models. Vol 11 applies Ch 6's policy gradients to language models, with a learned reward model.

## Notation decisions (volume-wide)

- Capital S_t, A_t, R_{t+1} are random variables. The reward for A_t is
  R_{t+1} (Ch 1 whybox). Ch 2 writes R_t for a bandit pull and says why in a
  sidenote. Ch 7 and Ch 8 use lower-case s_t, a_t for specific game positions
  and logged trajectories.
- Dynamics are p(s′, r | s, a) and p(s′ | s, a). The return is G_t, the
  discount γ, and J(π) or J(θ) is the expected return.
- True values are v_π, q_π, v_*, q_* (lower case). The agent's estimates are
  V, Q (upper case; Ch 4 says so). Function approximation writes Q(s, a; θ)
  (Ch 5) and V(s; w) (the Ch 6 critic). The advantage is a capital A_π(s, a),
  so it does not clash with the action a (sidenotes in Ch 5 and Ch 6).
- The step size is α throughout, with Ch 5's sidenote linking it to Vol 5's
  η. ε is always `\varepsilon`: ε-greedy, PPO's clip range and the priority
  offset all use the same glyph.
- The TD error is δ_t. The TRPO trust-region radius is δ_KL so that it does
  not clash with δ_t.
- The policy is π(a|s); a parametrised policy is π_θ(a|s) (Ch 5 hand-off and
  Ch 6).
- Spelling is British, with "rule book" as two words. Published titles keep
  their own spelling (*Proximal Policy Optimization*, *Dueling networks*).

## Volume-editor changes (this pass)

- Wrote the preface, with a chapter-dependency figure.
- `main.tex`: unique hyperref anchors for chapter-numbered boxes and the title
  page, which removed 53 duplicate-destination warnings, and tocdepth 1 (both
  as in Vol 7).
- Solutions: each chapter's section now has a TOC entry and a running head.
- Notation: `\epsilon` changed to `\varepsilon` in Ch 1, Ch 5 and Ch 6 and in
  `ch06_clip.py`. In Ch 6's step-size figure and its text, η changed to α to
  match the chapter's step size. The Ch 5 hand-off now uses π_θ(a|s) to match
  Ch 6.
- Cross-references: Ch 8's off-policy-evaluation paragraph now points back to
  the probability ratio in Ch 6, so importance sampling is presented as the
  same idea. A hard-coded "Chapter 4" in a Ch 8 whybox title and "Chapter 5"
  in a Ch 6 figure are now `\ref`s. "rulebook" is now "rule book" in Ch 7.
- Visual: in `ch04_match.py`, the "blamed" annotation drew only a stray
  arrowhead; it now shows a proper arrow.

## Known limitations

- Every chapter is 35–39 pages and about 10–12k words by detex (perhaps
  8.5–10k words of prose), which is above the style bible's 20–30 pages and
  8,500 words. Chapter editors chose not to cut because of the figure density
  (12–13 figures each).
- Ch 4's Q-learning listing is 27 lines, two over the 25-line guideline.
- Ch 6 has one key-idea box that still uses a local `unbreakable` setting.
- Ch 7 has three pages that end with white space because of float placement.
- Plain-text cross-volume references (`\seevol`) to Vols 10 and 11 assume the
  chapter numbering in SERIES_PLAN.md. Recheck them once those volumes exist.
