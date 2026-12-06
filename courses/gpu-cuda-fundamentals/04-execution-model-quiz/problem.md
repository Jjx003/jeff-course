# Execution Model Checkpoint

Part I built one picture of the machine: you write the code of one thread, launch it over a grid of blocks, and the hardware runs those threads 32 at a time on SMs that can hold only so many at once, hiding memory latency by always having another warp ready. Part II is about memory, and every argument in it leans on that picture. This quiz checks that it is solid before you build on it.

The twelve questions cover:

- **Index arithmetic.** The global index in one and two dimensions, how many threads a ceil-division launch leaves idle, and how many elements one thread of a grid-stride loop handles (module 2).
- **Warps.** How a 1D or 2D block is cut into warps, and which branches make the lanes of a warp disagree (module 3).
- **Occupancy.** How many warps an SM can hold, given a kernel's registers, shared memory and block size, and why fewer warps with more independent work per thread can do just as well (module 3).
- **Latency hiding.** Little's law, for the threads a GPU needs to keep its memory busy (module 1) and for the warps a scheduler needs to issue every cycle (module 3).
- **Timing.** What a CPU stopwatch measures around an asynchronous launch (module 2).

Eight of the twelve are generated with new numbers on each attempt, so retaking the quiz is practice, not memory. Those eight are short calculations. Work each one on paper before looking at the options: the wrong options are the answers that the common slips produce, such as swapping x and y, counting blocks instead of warps, or forgetting that a resource is allocated per whole block. Every explanation shows the arithmetic, so a miss tells you exactly which step went wrong.
