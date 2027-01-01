# Checkpoint: Scaling and Parallelism

Fifteen questions on modules 21 through 23. Two need arithmetic, so keep these at hand:

- **Compute-optimal size:** start from $C = 6ND$ with $D = 20N$, where $C$ is training FLOPs, $N$ parameters and $D$ tokens. Solve for $N$, then get $D$.
- **Pipeline bubble:** idle slots divided by total slots, $(P-1)/(M+P-1)$, for $P$ stages and $M$ microbatches.

For the rest, ask what is being minimized, or what must be sent between devices. One question uses **MFU**, the fraction of the hardware's peak FLOP/s spent on useful model work.
