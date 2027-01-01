# Deck: Scaling and Parallelism

Thirty-two cards on modules 30 and 31. Answer out loud before you flip, and grade the reasoning, not just the name.

- **For a parallelism card, include what is sent and how often.** "Tensor parallelism splits matrices within a layer" is half an answer. Add "it costs two all-reduces per layer in each of the forward and backward passes, so it stays on fast links" and it is complete.
- **For a scaling card, say which cost is being minimized.** Training compute and serving cost give different answers to "what size model?"
- **For a formula card, try one number.** For the pipeline bubble, 4 stages and 4 microbatches leave 3 of 7 slots idle, or 43%.

Symbols change meaning between topics. In scaling laws, $N$ is parameters and $D$ is training tokens. In collectives, $N$ is the tensor size in bytes and $P$ the number of devices. In the pipeline formula, $P$ is stages and $M$ microbatches. In the ZeRO cards, $\Psi$ is the parameter count; in billions, it gives answers in GB.
