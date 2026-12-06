# How to Take This Course

**Predict, then run.** Every lab prints timings on stderr. Before each Run, write down the number you expect, for example "the strided version will be about 8 times slower". Being wrong in a specific way is how the model in your head gets corrected. Being vaguely right teaches nothing.

**Compare ratios, not absolutes.** Your GPU is probably not an RTX 2070 SUPER. A newer card will post bigger numbers everywhere. The *ratios* the course cares about (coalesced against strided, tiled against naive, fused against unfused) are properties of the ideas, and they travel between cards far better than raw GB/s.

**Keep the four numbers in your head.** Bandwidth (448 GB/s), FP32 peak (9.1 TFLOP/s), their ratio (about 20 FLOP per byte), and DRAM latency (about 300 ns). Almost every performance argument in this course is one of those numbers multiplied or divided by another. Your own card's versions are on its spec sheet, and the Theory tab shows how to derive them.

**Start the first lab early.** The first run downloads about 150 MB of Python packages (CuPy plus NVIDIA's runtime compiler), then caches them. If you want to confirm your setup before module 2, open its lab and press Run on the untouched starter. It should print a list of `False` checks, not an error.

**When a lab crashes the GPU.** An out-of-bounds write inside a kernel is reported as `cudaErrorIllegalAddress` (or a similar CUDA error), and after it every later GPU call in that program fails too, because the CUDA context is broken. The labs' checks keep going and print `False`, but only the *first* error on stderr is the real one. Fix that, and the rest usually disappear.

# A Self-Test Before You Move On

Answer without looking, then check against the reading:

1. What does Little's law say, and why does it imply a GPU needs tens of thousands of threads?
2. Which is larger on the reference card: the register file of the whole chip, or the L2 cache? Why does the design make sense?
3. What are the host and the device, and roughly how much faster is the device's memory than the link between them?
4. Where does 9.1 TFLOP/s come from? Where does 448 GB/s come from?
5. Vector addition does about 0.08 FLOP per byte. Is it memory-bound or compute-bound, and by roughly what factor?

If any answer took more than a few seconds, reread that section. Module 3 builds directly on questions 1 and 2, and all of Part II on question 5.

# Further Reading

- NVIDIA, *CUDA C++ Programming Guide*: the "Programming Model" and "Hardware Implementation" chapters, and the compute-capability table in the appendix. It is the authoritative source for every limit this course quotes.
- NVIDIA, *Turing Architecture Whitepaper* (2018): the SM diagram, with the four processing blocks, is on its SM page.
- Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors*, 4th edition (2022): the standard textbook, and this course's closest companion.
- Vasily Volkov, *Understanding Latency Hiding on GPUs* (PhD thesis, UC Berkeley, 2016): Little's law applied to GPUs in depth. Chapter 1 is readable on its own.
