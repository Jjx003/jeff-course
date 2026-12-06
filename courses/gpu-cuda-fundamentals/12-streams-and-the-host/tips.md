# When Overlap Goes Wrong

Stream bugs are unpleasant because the program usually still runs, and often still produces the right answer, just slowly, or right only by luck. Every symptom below was produced on the reference machine by breaking the main article's pipeline (256 MB in, a kernel, 256 MB out, 3 streams) in one specific way. For comparison, the correct pipeline took about 40 ms and the one-stream version 65–67 ms.

**The pipeline is no faster than the serial version, or slower.** Check that the host arrays are pinned. With `np.empty` arrays in place of `cupyx.empty_pinned`, the 3-stream pipeline took 96–106 ms, slower even than the serial version with pinned memory. The reason is visible in one call: `d.set(h, stream=s)` from a 256 MB pageable array returned to Python only after about 37 ms, with the copy already finished, so the host could not queue the next chunk's work until each copy was done.

**Chunked, but no speedup at all.** Check that the chunks actually go to different streams. Eight chunks issued to a single stream took 67–68 ms, the same as no chunking: one stream is one in-order queue, so nothing can overlap.

**Faster than expected, and wrong.** Check that the kernel launch is inside `with s:`. Without it, the kernel goes to the default stream. With non-blocking streams, the default stream does not wait for their copies, so each kernel ran before its chunk had arrived. The run took 36–38 ms, quicker than the correct pipeline, and about 95% of the output was wrong. Worse, the same bug gave *correct* output when the device buffers still held the same data from an earlier run, because the kernel read stale input that happened to be right. When you test a pipeline, clear the device buffers first (`d_in.fill(0)`, `d_out.fill(0)`) so a race cannot hide behind leftovers.

**Correct, but most of the overlap is gone.** Same bug, but with streams created as plain `cp.cuda.Stream()`. Now the default-stream kernel synchronizes with the blocking streams, so the result is right, but the run took 57–61 ms instead of 40. If a pipeline is correct and barely faster than serial, look for work on the default stream.

**The last few elements are never processed.** Check the chunk boundaries. With `c = n // chunks` and chunk `k` covering `[k*c, (k+1)*c)`, splitting $2^{26}$ elements into 6 chunks leaves the last $2^{26} \bmod 6 = 4$ elements untouched: they stayed at whatever the output buffer held (zeros, in the test), and the timing looked perfect. Compute edges as `k * n // chunks` for `k` from 0 to `chunks`, which always covers all `n`.

**The host array is partly zeros, or partly old data.** Check that you synchronized before reading it. `get(..., blocking=False)` only queues the copy. Reading the pinned output array immediately after the loop found 20–30 million of its 67 million elements still zero; after `stream.synchronize()` every one was correct.

**A copy "runs" at thousands of GB/s.** You timed an asynchronous copy without waiting for it. A 256 MB pinned copy queued with `set(..., stream=s)` returned to the stopwatch after 0.06 ms, which would be over 4,000 GB/s. With `s.synchronize()` before reading the clock, it took 21.3 ms: 12.5 GB/s, the real link rate.

# Habits

**Keep data on the device.** The link is 27 times slower than device memory, and every copy costs about 30 µs before a byte moves. Copy inputs once, run every step of the computation on the device, and copy back only what the host must see.

**Never time without a synchronize.** A stopwatch around GPU work measures the launches. Use events for GPU time, or synchronize before reading the clock for wall time, and warm up first.

**Look for synchronization points in hot loops.** `.item()`, `.cpu()`, `print(tensor)`, `float(x[0])` and `if tensor:` each cost a round trip and idle the GPU. Accumulate on the device and read back occasionally. PyTorch can find these for you: `torch.cuda.set_sync_debug_mode("warn")` makes it warn whenever an operation synchronizes the host with the GPU.

**Pin once, reuse.** Allocate pinned staging buffers before the loop, never inside it, and do not pin more memory than your pipeline needs in flight.

**Fuse before you graph.** If a sequence of small kernels is launch-bound, a CUDA graph removes the launch cost, but fusing them removes the launches and the memory traffic between them. Graph what cannot be fused.

**Measure your own machine.** Launch and synchronize costs depend on the operating system and driver model; transfer rates depend on the PCIe generation and the host. Run the questions below against your numbers, not the reference card's.

# A Self-Test Before the Final Test

Answer without looking, then check against the reading:

1. Derive the peak one-direction rate of a PCIe 3.0 ×16 link. Why does a large copy reach only about 12 GB/s?
2. A copy costs $t_0 + n/B$. At what size does it reach half the link rate, and roughly what is that size on the reference machine?
3. Why is a copy from pageable memory about half the speed of one from pinned memory, and why can it not overlap with anything?
4. What does the legacy default stream synchronize with, and how do you create a stream that it does not synchronize with?
5. Three equal stages of length $s$, split into $K$ chunks across streams: what is the ideal total time? Why did the reference machine not reach it?
6. Below roughly what size is an elementwise kernel launch-bound on the reference card? Which remedy helps a launch-bound chain, which helps a bandwidth-bound one, and why?
7. List four operations that make the host wait for the GPU. Which of them did the measurements show costing more than a bare synchronize, and why?
8. What does a CUDA graph fix, what does it store by value, and why does that make it a poor fit for changing shapes?

# Further Reading

- NVIDIA, *CUDA C++ Programming Guide*: the sections on asynchronous concurrent execution (streams, the default stream, implicit synchronization, events, stream priorities) and on CUDA Graphs (stream capture, instantiation, updating executable graphs).
- Mark Harris, "How to Optimize Data Transfers in CUDA C/C++", NVIDIA Developer Blog (2012): pinned versus pageable memory and batching small transfers, with measurements.
- Mark Harris, "How to Overlap Data Transfers in CUDA C/C++", NVIDIA Developer Blog (2012): the chunked copy/compute pipeline this module measured, including how it behaved on older GPUs with a single copy engine.
- PyTorch documentation, "CUDA semantics": asynchronous execution, streams, the caching allocator, pinned memory buffers and CUDA graphs, from the framework's side.
- The Triton documentation's introduction and tutorials, for the block-level programming model described at the end of the main article.
