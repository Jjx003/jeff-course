# The Reinforcement Learning Loop

Supervised learning is a closed book exam with an answer key. Someone hands you inputs, someone hands you the right outputs, and your only job is to close the gap. Reinforcement learning throws away the answer key and replaces it with something much stranger: a number that shows up occasionally, often late, and only tells you *how it went* — never *what you should have done*.

That one change breaks almost every assumption the rest of machine learning rests on, and it is why RL gets its own course.

## The loop

Everything in RL is a conversation between two parties:

- The **agent** — the thing that decides. In this course it will be a table of numbers, then a 2×4 matrix, then a tiny language model. The size never changes the logic.
- The **environment** — everything the agent doesn't control. A slot machine floor, a slippery maze, a cart with a pole on it, a reward model scoring text.

The conversation has exactly one shape, repeated forever:

```mermaid
flowchart LR
  A["Agent<br/>picks action a"] -->|a| E["Environment"]
  E -->|"next state s'"| A
  E -->|"reward r"| A
```

At time $t$ the agent sees a state $s_t$, picks an action $a_t$, and the environment answers with two things: a reward $r_{t+1}$ and the next state $s_{t+1}$. That's it. Every algorithm you will build — epsilon-greedy, value iteration, Q-learning, SARSA, REINFORCE, RLHF — is a different way of turning that stream of $(s, a, r, s')$ tuples into better decisions.

> **Key idea:** RL has exactly one interface — $(s, a, r, s')$ tuples in, behaviour out — and the entire field is a catalogue of what to *accumulate* from that stream: averages of rewards (bandits), tables of expected futures (Q-learning), or gradients on the behaviour itself (REINFORCE). When you meet a new algorithm, the first question is always "what is it accumulating, and toward what target?"

The agent's goal is not the next reward. It is the **return**: the total reward from here to the end,

$$
G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2 r_{t+3} + \cdots
$$

where $\gamma \in [0, 1]$ is the **discount factor** — a knob for how much the future matters. At $\gamma = 0$ the agent is a goldfish; at $\gamma = 1$ a move now and a move in a hundred steps count the same. Most of this course's labs run at $\gamma$ between 0.95 and 0.99, which roughly means "care about the next 20 to 100 steps." The cliff walk in module 7 uses $\gamma = 1$: its episodes are short and always end, so the plain sum is already finite.

![Two panels. Left: the weight gamma to the k on a reward k steps ahead, for gamma 0.9, 0.95, and 0.99, with dotted vertical lines at their effective horizons of 10, 20, and 100 steps. Right: the cumulative fraction of total discounted weight against steps, crossing 63 percent at roughly one over one minus gamma for each curve.](/courses/reinforcement-learning/01-discount-horizons.svg)

## What makes this hard

Three things, and every one of them will bite you personally in the labs.

**1. The reward doesn't say what was right.** A supervised loss says "the label was *cat*, you said *dog*, fix that." A reward says "-13." Which of the thirteen moves was the mistake? Was there even a mistake, or was that the best available game? Untangling this is called the **credit assignment problem**, and half the machinery in this course — discounting, TD targets, returns-to-go — exists to solve it.

**2. You generate your own data.** In supervised learning the dataset just sits there. In RL, the agent only learns about the states its own behaviour visits. An agent that never tries the left corridor has no data about the left corridor, forever. This is the **exploration/exploitation trade-off**: milk what you know, or pay to find out what you don't. You will meet it in its purest form in the very next module, where it is the *entire* problem.

**3. The data moves when you learn.** Improve the policy and you change which states you visit, which changes the data, which changes the next update. Training data in RL is a moving target drawn from your own current behaviour — which is why RL training curves lurch, plateau, and occasionally collapse in ways a supervised loss never does. You will watch this happen live.

## The formal name: an MDP

The loop above has a name you will see everywhere: a **Markov decision process**, or MDP.

**Definition (MDP):** a set of states, a set of actions, a transition rule $P(s' \mid s, a)$ giving the probability of landing in $s'$ after taking $a$ in $s$, a reward for each transition, and the discount $\gamma$. The word **Markov** is the assumption that makes it tractable: where you go next depends only on the current state and action, not on the path that got you there.

That assumption is about how you *define* the state, not about the world. A cart-pole described by its position and angle alone is not Markov — you cannot tell which way it is falling — but add the two velocities and it is. The Theory tab draws a small MDP as a graph and solves it by hand, in two equations.

## Policies and values

Two objects organize the whole field.

**Definition (policy):** $\pi(a \mid s)$ is the agent's behaviour — for each state, a probability distribution over actions. It is the thing we ultimately want.

**Definition (value functions):** $V^\pi(s)$ is the expected return starting from state $s$ and following $\pi$ thereafter; $Q^\pi(s, a)$ is the expected return from taking action $a$ in $s$ first, *then* following $\pi$. Values are always relative to a policy — "how good is this state" has no answer until you say who is driving.

The two halves of the course correspond to which object you learn directly. Modules 4–8 learn **values** and read the policy off them (act greedily: take the action with the biggest $Q$). Modules 9–14 learn the **policy** itself and use values only as a helper. Both roads lead to the same place; they trade off differently, and by module 10 you'll have walked both.

## How this course works

The rhythm alternates: a reading like this one, a lab, a quiz to check the ideas stuck. The labs are the point, and they work differently from most coding exercises.

Every lab is one Python file with three zones: an **environment** (provided — read it, it's short, and there is no library magic hiding anything), a **your code** zone with `TODO` functions, and a **training harness** (provided). You implement the decision-making core; the harness runs the experiment.

While your code runs, it streams telemetry to the **Lab tab** on the left. That's where this course actually lives:

- **Learning curves** grow in real time as episodes finish.
- **Value heatmaps and policy arrows** repaint as the numbers change — you can literally watch value propagate backward from a goal.
- **Recorded episodes** replay the agent at chosen checkpoints, so the flailing untrained agent and the confident trained one sit side by side.
- When training ends, several labs hand the browser the **trained policy itself**: you can drop the gridworld agent on any square, shove the balanced cart-pole and watch it recover, or sample fresh text from your trained model — all running locally in the page, on the exact dynamics you trained against.

Press **Run** (`Ctrl+Enter`) for the live experience. **Submit** (`Ctrl+Shift+Enter`) re-runs the file and grades the deterministic check lines it prints; all training uses fixed seeds, so a correct implementation produces the same verdicts every time.

One habit to start now: when a lab misbehaves, look at the *pictures* before the numbers. A policy arrow pointing into a wall, a learning curve that climbs then dives, a value map that never spreads past the first corridor — each is a specific bug, and you will learn to read them the way you read a stack trace.

## Where the road goes

The ladder for the rest of the course, and what each rung adds (quizzes after each part are left out):

| Part | Module | You build or read | The new idea |
|---|---|---|---|
| I — Foundations | 2 | ε-greedy + UCB bandit | exploration, incremental means |
| II — Value-Based Control | 4 | value iteration | Bellman equations, planning with a model |
| | 6 | Q-learning | learning values from raw experience |
| | 7 | SARSA vs Q-learning | on-policy vs off-policy, and why it matters |
| III — Policy Gradients | 9 | (reading) policy gradients | the log-derivative trick: a gradient without a model |
| | 10 | REINFORCE on CartPole | learning the policy directly |
| IV — RL for Language Models | 12 | (reading) RL for language models | the token MDP, RLHF, and the KL leash to a reference |
| | 13 | REINFORCE on a tiny LM | text generation as a policy |
| | 14 | reward hacking + KL fix | the core mechanics of RLHF alignment |

By module 14 you will watch a language model exploit a badly designed reward in real time — and then fix it with the same trick production RLHF pipelines use. Everything before that is the ladder that makes the trick obvious rather than magical. Module 15 is the final test. Modules 16–18 are an optional appendix: deep RL, the RL behind today's reasoning models, and the open problems.
