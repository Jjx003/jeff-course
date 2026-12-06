# Streams and the Host: Keeping the GPU Fed

Every kernel in this course so far has been timed in isolation: its data already sat in device memory, and GPU events measured only the time the SMs spent on it. Real programs are not like that. A training step starts with a batch in host memory, a Python loop decides what to launch next, and somewhere a line of code asks for a loss value to print. On the reference card, a kernel can read 256 MB of device memory in under a millisecond, while copying those 256 MB from the host takes over twenty. And a loop of fast kernels can leave the GPU idle most of the time, because the host keeps stopping to wait for it.

This module is about everything around the kernel: the link data has to cross, the queues the host fills, the cost of each launch, and the moments when the host has to wait. By the end you should be able to predict, with numbers, when a copy or a launch dominates a program, how to overlap copies with compute, and what PyTorch, CUDA graphs, `torch.compile` and Triton are each doing about it. Every number quoted here was measured on the reference machine by one script, `tools/course-figures/gpu_data/measure_12.py`, and every CuPy snippet on this page was run there too.

## The link between host and device

Module 1 introduced the **host** (the CPU and its RAM) and the **device** (the GPU and its DRAM), and noted that a kernel can only read device memory. Data therefore crosses between them over **PCIe**, the expansion bus the card is plugged into. A PCIe link is a bundle of **lanes**, each a pair of one-way serial connections, one per direction. The reference card sits in a PCIe 3.0 slot with 16 lanes (written ×16), which `nvidia-smi` confirms. Each PCIe 3.0 lane signals at 8 GT/s (gigatransfers per second, one bit per transfer), and every 130 bits on the wire carry 128 bits of data; the other 2 bits are framing that lets the receiver find block boundaries.

Before opening it: what is the most data a PCIe 3.0 ×16 link can carry in one direction per second?

> **Derivation (PCIe 3.0 ×16 peak):** Per lane, $8 \times 10^9$ bits per second on the wire, of which $128/130$ is data: $8 \times 10^9 \times \tfrac{128}{130} \approx 7.88 \times 10^9$ bits/s. Sixteen lanes: $126 \times 10^9$ bits/s. Divide by 8 bits per byte:
>
> $$8 \times 10^9 \times \frac{128}{130} \times 16 \,/\, 8 \approx 15.75 \times 10^9\ \text{bytes/s} = 15.75\ \text{GB/s}.$$
>
> Because each lane has a wire pair per direction, that figure applies to each direction separately.

A large copy from host to device measured about **12.4 GB/s** on the reference machine (11.5–12.6 GB/s across four runs), about 79% of 15.75. The rest goes to the packets the data travels in (each carries a header alongside its payload), to link-level acknowledgements, and to the copy machinery's own overheads. Device to host was slightly slower, 11–12 GB/s. Compare that with the 340–390 GB/s a kernel gets from device memory: a kernel that reads 256 MB spends under a millisecond doing it, and copying those 256 MB across the link took 21 ms, about 27 times longer.

### A fixed cost, then the rate

The link rate only tells you about large copies. Every copy also pays a fixed cost before any bytes move: the host call, the driver work, programming the transfer hardware, and reporting completion back. The simplest useful model is

$$
t(n) = t_0 + \frac{n}{B},
$$

where $n$ is the number of bytes, $t_0$ the fixed cost and $B$ the link rate. The measurement script timed one CuPy copy of every power-of-two size from 4 KB to 256 MB and fitted this model to the times. It fits closely, with $t_0 \approx 29\ \mu\text{s}$ and $B \approx 12.4$ GB/s for pinned host-to-device copies (pinned memory is the next section's subject).

![Log-log plot of effective copy bandwidth, bytes divided by wall time, against copy size from 4 KB to 256 MB, measured on the reference card. Four measured curves: pinned host-to-device and device-to-host in teal, pageable host-to-device and device-to-host in amber, labelled pinned and pageable at their right ends, with solid lines for host to device and dashed for device to host. All four start together near 0.14 GB/s at 4 KB and rise with slope one, meaning time is constant, until a few hundred KB. The pinned curves flatten at about 12 GB/s from 4 MB upward, the pageable ones at about 6.5 to 7.5 GB/s. A dotted dark model curve, 29 microseconds plus bytes over 12.4 GB/s, lies on the pinned host-to-device data, with a circle marking where it reaches half speed, at about 350 KB. A dash-dotted horizontal line marks the PCIe 3.0 x16 raw rate of 15.75 GB/s.](/courses/gpu-cuda-fundamentals/12-transfer-sweep.svg)

Read the figure from the left. A 4 KB copy took about 29 µs whether the memory was pinned or not, which is an effective rate of $4096 / 29 \times 10^{-6} \approx 0.14$ GB/s, about 1% of the link. Small copies are all fixed cost. A useful landmark is the size at which a copy reaches half the link rate.

Before opening it: at what size $n$ does the effective rate $n / t(n)$ equal $B/2$?

> **Derivation (half-speed size):** Set $\dfrac{n}{t_0 + n/B} = \dfrac{B}{2}$. Cross-multiplying, $2n = B t_0 + n$, so $n_{1/2} = t_0 B$: the size at which the fixed cost and the byte time are equal. On the reference machine, $29 \times 10^{-6}\ \text{s} \times 12.4 \times 10^{9}\ \text{B/s} \approx 360{,}000$ bytes, about 350 KB. Below that, most of a copy's time is overhead.

> **Pitfall:** Copying a batch as many small pieces (one tensor per sample, one row at a time) pays $t_0$ for every piece. A thousand 4 KB copies cost about $1000 \times 29\ \mu\text{s} \approx 29$ ms. The same 4 MB as one copy costs $29\ \mu\text{s} + 4.2 \times 10^6 / 12.4 \times 10^9\ \text{s} \approx 0.37$ ms, roughly 80 times less. Gather into one buffer on the host first, then copy once.

## Pageable and pinned memory

The amber curves in the figure level off at about half the teal ones. To see why, you need one fact about how an operating system manages memory.

A program's addresses are **virtual**: the operating system maps them, in chunks called **pages** (4 KB on x86), onto physical RAM, and it is free to change that mapping at any time. It can move a page, or write it out to disk and reuse the RAM, and the program never notices, because the next access is quietly redirected. Ordinary memory from `malloc` or `np.empty` is **pageable** in this sense.

The GPU's copy hardware does not go through the CPU at all. It uses **direct memory access (DMA)**: the GPU reads or writes host RAM by physical address, over PCIe, while the CPU does other things. That only works if the physical pages cannot move while the transfer is in flight. So the driver needs **pinned** (also called **page-locked**) memory: host memory the operating system has promised not to move or swap out.

When you copy from pageable memory, the driver does not pin your array. It copies your data, piece by piece, into a pinned staging buffer it owns, and the DMA engine transfers from there. That is an extra host-memory copy on every transfer.

Before opening it: the reference machine's CPU copies memory at about 12–14 GB/s (measured with `np.copyto` on 256 MB), and pinned DMA runs at about 12.4 GB/s. If the staging copy and the DMA ran one after the other, what rate would a pageable copy get?

> **Derivation (pageable rate, no overlap):** Each byte is copied twice in sequence, so the times per byte add: $\dfrac{1}{B_\text{pageable}} = \dfrac{1}{B_\text{memcpy}} + \dfrac{1}{B_\text{DMA}}$. With $B_\text{memcpy} = 14.4$ and $B_\text{DMA} = 12.4$ GB/s (the committed run), $B_\text{pageable} = 1 / (1/14.4 + 1/12.4) \approx 6.7$ GB/s. Across four runs the prediction ranged 5.9–6.7 GB/s, because the host memcpy rate varied.

The measured pageable rates were 5.7–7.6 GB/s host to device and 5.7–6.6 GB/s device to host, close to that no-overlap prediction. The driver may overlap its staging with the DMA to some degree, but on this machine the result is not far from paying for both copies in full.

Pageable copies have a second cost that matters more than their speed: they cannot be asynchronous. A copy from pinned memory can be queued and the host call returns immediately. A copy from pageable memory has to be staged by the CPU, so the call only returns once the data has been taken care of. On the reference machine, a 256 MB `set()` from pinned memory returned to Python in 0.06 ms; the same call from a pageable array returned after 37 ms, when the copy was already complete. The next section's overlap is impossible without pinned memory.

In CuPy, `cupyx.empty_pinned` gives you a NumPy array whose storage is pinned, and `cp.cuda.alloc_pinned_memory` gives you raw pinned bytes you can view with NumPy:

```python
import numpy as np
import cupy as cp
import cupyx

n = 1 << 24
h = cupyx.empty_pinned((n,), dtype=np.float32)       # a numpy array in page-locked memory
mem = cp.cuda.alloc_pinned_memory(n * 4)             # the lower-level route: raw pinned bytes
h2 = np.frombuffer(mem, dtype=np.float32, count=n)   # ...viewed as a numpy array
```

Both come from CuPy's pinned memory pool, which keeps freed blocks for reuse rather than returning them to the operating system.

Pinning is not free. Allocating 256 MB of pinned memory took about 81–83 ms on the reference machine, against 45–49 ms to allocate and touch the same amount of ordinary memory. And pinned pages are RAM the operating system can no longer move or reclaim, so pinning a large fraction of a machine's memory leaves less for everything else, including the rest of your own program.

> **Key idea:** Pin a few staging buffers, once, and reuse them for every transfer. Do not pin everything, and do not pin inside a loop. PyTorch's `DataLoader(pin_memory=True)` follows exactly this pattern: worker processes fill batches, and each batch is copied into pinned memory so the copy to the GPU can be fast and asynchronous.

## Streams: queues of GPU work

Module 2 showed that a kernel launch returns immediately: the host drops the launch into a queue and moves on, and the GPU works through the queue in its own time. That queue has a name.

> **Definition:** A **stream** is an in-order queue of GPU work: kernel launches, copies, memory sets and events. Work in one stream runs in the order it was issued, each item starting after the previous one finishes. Work in *different* streams has no ordering between them, so the GPU may run it at the same time.

Every launch and copy you have made so far went into a single stream, CuPy's **default stream**. Check `cp.cuda.get_current_stream()`: it is `cp.cuda.Stream.null`, whose handle is 0. CUDA calls it the **legacy default stream** (or null stream), and it has one special property: it synchronizes with every other *blocking* stream on the device. Work issued to it waits until all earlier work in blocking streams has finished, and work issued afterwards to a blocking stream waits for it. A stream created with `cp.cuda.Stream()` is blocking in this sense. One created with `cp.cuda.Stream(non_blocking=True)` opts out.

This is easy to check. The measurement script runs a kernel that spins for about 46 ms on a second stream, then launches an empty kernel on the default stream and times how long until that empty kernel has finished.

Before reading on: predict both times, for a blocking second stream and a non-blocking one.

> **Answer:** Blocking second stream: the empty kernel finished after **46 ms**. It had to wait for the spinning kernel, although the two had nothing to do with each other. Non-blocking second stream: **0.1 ms**. Nothing is shared between the two kernels in either case; only the stream flag changed.

> **Pitfall:** A single stray operation on the default stream (a CuPy call made outside your `with stream:` block, for instance) serializes everything around it, and the overlap you designed silently disappears. Give every piece of pipelined work an explicit stream, and create those streams with `non_blocking=True`.

Why would the GPU be able to run two things at once? Because copies and kernels use different hardware. The SMs run kernels. Transfers are handled by separate **copy engines**, DMA units that move data across PCIe with no SM involvement. The CUDA runtime reports how many through the device property `asyncEngineCount`, and the CUDA C++ Programming Guide notes that a device with a value of 2 can overlap copies in both directions with kernel execution. The reference card reports 6 (read it with `cp.cuda.runtime.getDeviceProperties(0)["asyncEngineCount"]`). So a copy to the device, a copy from the device and a kernel can all be in progress at once, provided each is in a different stream and nothing forces them apart.

The two directions do not get the full link each, though. On the reference machine, copying 64 MB to the device took about 5.5 ms and 64 MB back about 5.8 ms; issued together on two streams they finished in about 8.2 ms. That is well under the 11.3 ms of doing them one after the other, but well over the 5.8 ms that full-duplex PCIe would allow: combined, the two directions moved about 16 GB/s, not 24. Something between the copy engines and host RAM is shared. Which part depends on the platform, so measure yours rather than assume.

## Overlapping copies with compute

Suppose a program must copy 256 MB to the device, run a kernel on it, and copy 256 MB of results back, and the kernel's arithmetic makes it take about as long as either copy. The measurement script built exactly that case: copy in 21 ms, kernel 21–22 ms, copy out 23 ms. In one stream the three stages run back to back, and the whole job took **65–67 ms**.

The GPU was mostly idle during that time. While the first copy ran, the SMs had nothing to do; while the kernel ran, both copy engines sat idle. The fix is a pipeline: cut the array into chunks, give each chunk its own stream, and issue copy in, kernel, copy out for every chunk. Chunk 2's copy then runs during chunk 1's kernel, and chunk 1's copy back runs during chunk 2's kernel.

```python
streams = [cp.cuda.Stream(non_blocking=True) for _ in range(3)]
edges = [k * n // chunks for k in range(chunks + 1)]   # chunk k is [edges[k], edges[k+1])
for k in range(chunks):
    s = streams[k % len(streams)]
    lo, hi = edges[k], edges[k + 1]
    d_in[lo:hi].set(h_in[lo:hi], stream=s)                        # 1. copy in, on s
    with s:                                                       # 2. kernel, on s
        work(((hi - lo + 255) // 256,), (256,),
             (d_in[lo:hi], d_out[lo:hi], np.int32(hi - lo), iters))
    d_out[lo:hi].get(stream=s, out=h_out[lo:hi], blocking=False)  # 3. copy out, on s
for s in streams:
    s.synchronize()                                               # wait for all three queues
```

Here `h_in` and `h_out` are pinned arrays from `cupyx.empty_pinned`, `d_in` and `d_out` are device arrays, and `work` is a `RawModule` kernel. Four details carry the whole design. `set(..., stream=s)` queues the copy on `s`. `with s:` makes `s` the current stream, so the kernel launch goes there instead of the default stream. `get(..., blocking=False)` queues the copy back on `s` and returns at once instead of waiting; `out=` must be pinned for that to be truly asynchronous. And the chunk edges are computed as `k * n // chunks`, so they cover all `n` elements even when `chunks` does not divide `n` (the tips page shows what happens when they do not).

![Two timelines on a shared time axis from 0 to 70 ms, each with three lanes: copy in, kernel on the SMs, and copy out. Top, one stream: a 21 ms copy-in bar, then a 21 ms kernel bar starting where it ends, then a 23 ms copy-out bar, finishing at 65 ms. Bottom, three streams with one chunk each, coloured by stream: three 7 ms copy-in bars back to back; kernel bars for chunks 1, 2 and 3 each starting as their chunk's copy-in finishes; copy-out bars following each kernel, the last ending at 37 ms. The title of the lower timeline gives ideal 37 ms, measured 40 ms, and dotted markers show where each schedule is done, at 65 ms and 37 ms.](/courses/gpu-cuda-fundamentals/12-stream-pipeline.svg)

How much can a pipeline save? With $K$ equal chunks and three stages that each take $s$ for the whole array (so $s/K$ per chunk), the first chunk has to pass through all three stages, and after that one chunk finishes every $s/K$.

Before opening it: what total time does that give, and what does it approach as $K$ grows?

> **Derivation (ideal pipeline time):** The first chunk finishes after $3s/K$. Each of the remaining $K-1$ chunks finishes $s/K$ after the one before it, because the busiest stage accepts a new chunk every $s/K$. Total:
>
> $$T(K) = \frac{3s}{K} + (K-1)\frac{s}{K} = s + \frac{2s}{K}.$$
>
> With $s \approx 22$ ms: $T(3) \approx 37$ ms, $T(16) \approx 25$ ms, and as $K \to \infty$, $T \to s$, the length of one stage. The two stages you would otherwise wait for are hidden entirely. (When the stages are unequal, the limit is the longest one.)

Here is what the reference card actually did:

| Schedule (256 MB in, kernel, 256 MB out) | Measured time |
|---|---|
| One stream, whole array | 65–67 ms |
| One stream, 8 chunks | 67–68 ms |
| 2 streams, 8 chunks | 45–49 ms |
| 3 streams, 3 chunks | 40–43 ms |
| 4 streams, 16 chunks | 39–42 ms |
| Just the two copies, together, on two streams | 32–35 ms |
| Longest single stage | 23 ms |

Three things stand out. Chunking inside one stream gains nothing: one queue runs in order, so nothing overlaps. Streams bring the job from 66 ms to about 40 ms, a 1.6–1.7× speedup, for a few lines of code. And the pipeline does not approach the 23 ms the formula promises for many chunks, because the formula assumed the copy in and the copy out each run at full speed while overlapping. The last-but-one row shows they do not: on this machine, moving 256 MB each way at the same time takes about 33 ms however you schedule it. That, plus the startup and drain at each end, is the real floor, and 39–42 ms is close to it.

The general lesson is the one the formula shows: overlap hides the *shorter* stages behind the longest. The best case is a program whose kernel time and copy time are similar. If the copy is 20 times longer than the kernel, overlap saves you at most the kernel's time, and the real fix is to copy less, for example by keeping data on the device between steps.

## Launch overhead: when the queue is the bottleneck

Every kernel launch costs host time before the GPU does anything: Python calls into CuPy, CuPy packs the arguments, the driver builds a command and adds it to the stream. That is **launch overhead**. The measurement script launched an empty kernel twenty thousand times in a row: each launch cost about **2.7 µs** of host time (2.5–2.9 µs across runs). The GPU executed those empty kernels at about the same rate, so here the host's launch rate was the limit.

A launch followed by a synchronize, a full round trip where the host waits for the GPU to report back, cost about **28 µs** (27–28.5 µs). CuPy array expressions add Python dispatch on top of the launch: `x *= a` cost about 9–10 µs of host time per call, and `x * a`, which also allocates a new result array from CuPy's memory pool, 17–20 µs. These were measured under Windows, whose default driver model adds its own batching of GPU commands. The same card under Linux can show noticeably different launch and synchronize costs, so treat these as this machine's numbers and measure your own.

A few microseconds sounds like nothing until you compare it with the work a kernel does.

Before opening it: a SAXPY-like kernel moves 12 bytes per element, and a plain copy on the reference card reaches about 340 GB/s. How many elements must it process before the kernel's own run time equals one 2.7 µs launch?

> **Answer:** Set the kernel's time equal to the launch cost: $12n / (340 \times 10^9) = 2.7 \times 10^{-6}$, so $n = 2.7 \times 10^{-6} \times 340 \times 10^9 / 12 \approx 76{,}000$ elements. An elementwise kernel over fewer than about a hundred thousand floats takes less time to run than to launch. Its speed is set by the host, and nothing inside the kernel matters.

A kernel whose useful work is shorter than its launch is called **launch-bound**. Deep-learning code produces them all the time: bias adds, activations, scalings and normalizations on small tensors, often at small batch sizes. There are two separate remedies, and the measurements show they fix different things.

- **Fusion**, from module 9: combine several operations into one kernel, which keeps intermediate values in registers. It removes launches *and* memory traffic.
- **CUDA graphs**: record a sequence of launches once, then replay the whole sequence with a single call. The driver does the setup work at recording time, so each replay costs far less host time than issuing every launch again. A graph removes launch overhead but changes nothing about what each kernel does.

CuPy records a graph by *capturing* a stream: between `begin_capture()` and `end_capture()`, launches issued to that stream are recorded instead of executed.

```python
y = cp.ones(1024, dtype=np.float32)
grid, block = (4,), (256,)
args = (y, np.int32(1024), np.float32(0.5), np.float32(1.0))

s = cp.cuda.Stream(non_blocking=True)
with s:
    s.begin_capture()             # from here, launches on s are recorded, not run
    for _ in range(10):
        step(grid, block, args)
    graph = s.end_capture()       # ten kernel nodes, chained in issue order
graph.launch(stream=s)            # replay all ten with one call
s.synchronize()
```

Here `step` is a `RawModule` kernel computing `x[i] = a * x[i] + b`. Running this snippet confirms that capture does not execute: `y[0]` is still 1.0 after `end_capture()`, and 1.999 after one replay (ten steps of $x \leftarrow 0.5x + 1$ from 1).

The measurement script ran those ten steps three ways, on a tiny array and a large one:

![Two horizontal bar charts, one above the other, measured on the reference card. Top, what one call costs in microseconds: an empty kernel inside a CUDA graph 0.8 of GPU time, an async kernel launch 2.7 of host time, a CuPy in-place op 9.9, a CuPy op making a new array 17.5, a launch followed by a synchronize 28, and reading one float back 30.7. Bottom, on a log scale, the time for ten steps of x equals a x plus b. At 1,024 elements: ten launches 46 microseconds, the same ten as one CUDA graph 9.9, one fused kernel 4.2. At 4,194,304 elements: ten launches 890 microseconds, the graph 880, the fused kernel 89.](/courses/gpu-cuda-fundamentals/12-launch-costs.svg)

On 1,024 elements, ten separate launches took about 45 µs (each launch with four arguments costs about 4.5 µs), a graph of the same ten about 10 µs, and one fused kernel about 4 µs. Inside a graph, an empty kernel cost about 0.8–1.1 µs of GPU time, against 2.7 µs launched one at a time. On 4 million elements, launches are irrelevant: each step takes about 90 µs of real memory traffic, so ten launches and the graph both took about 0.9 ms. The fused kernel took 0.09 ms, ten times less, because it reads and writes the 16 MB array once instead of ten times.

> **Key idea:** Graphs attack the per-launch host cost; fusion attacks both the launches and the memory traffic between them. For tiny kernels either helps. For large memory-bound ones only fusion does. The two combine: fuse what you can, then capture what is left as a graph.

## Synchronization points

Launch overhead is only a *throughput* cost as long as the host runs ahead of the GPU, issuing launches while earlier ones execute. The moment the host needs a result, it has to stop and wait for the queue to drain. Any operation that needs the GPU's result on the host is a **synchronization point**:

- an explicit wait: `cp.cuda.Device().synchronize()`, `stream.synchronize()`, `event.synchronize()`;
- a copy to the host: `.get()`, `cp.asnumpy()`, and in PyTorch `.cpu()`, `.numpy()` and `.tolist()`;
- turning a single device value into a Python number: `float(x[0])` in CuPy, `.item()` in PyTorch;
- printing a device array, which has to copy it to the host first;
- Python control flow that depends on device data, such as `if (x > 0).any():` or `while loss > tol:`, because Python cannot choose a branch until it has the value.

Each one costs at least a round trip, and while the host waits, it is not queuing more work, so the GPU also sits idle between the moment the queue empties and the moment the host issues the next launch. The measurement script ran a loop of 1,000 iterations of `x = a * x + b`, adding one synchronization point per iteration:

| Per iteration | 4,096 elements (kernel ≈ 5 µs) | 4 M elements (kernel ≈ 90–120 µs) |
|---|---|---|
| launch only, one synchronize at the end | 4.5–5.3 µs | 89–113 µs |
| launch, then synchronize | 28–37 µs | 122–154 µs |
| launch, then `float(x[0])` | 85–101 µs | 180–220 µs |
| launch, then `if bool(x[0] > 2.0): break` | 107–141 µs | 203–250 µs |

On the small array, a synchronize per iteration made the loop six to eight times slower, and a single scalar read-back per iteration about twenty times slower: the GPU was busy for about 5 µs out of every 90. The read-back costs more than a bare synchronize because it is a synchronize *plus* a separate small copy with its own fixed cost, plus the Python object. The branch adds a comparison kernel and a temporary array on top. Even on the large array, where the kernel is long enough to hide some overhead, one `float(x[0])` per iteration doubled the time.

> **Key idea:** Keep the host ahead of the GPU. Let values that the host needs accumulate on the device (a running loss, a count of bad steps) and read them back every hundred iterations, not every iteration. The first rule from module 1 applies to single numbers, too: keep data on the device.

## How PyTorch drives all this

PyTorch on a GPU is a host program built on exactly these mechanisms, and much of its behaviour follows from them.

**Every CUDA operation is an asynchronous launch.** `c = a + b` on CUDA tensors checks shapes and dtypes on the host, picks a kernel, and enqueues it on the *current stream* (the device's default stream, unless you select another with `torch.cuda.stream(...)`). It returns a tensor whose values do not exist yet. Your Python code races ahead while the GPU catches up, which is exactly the "host ahead of GPU" state the last section wants to preserve. Like CuPy, PyTorch adds its own per-operation dispatch cost on top of the raw launch, which is why models made of many small-tensor operations are so often launch-bound.

**The synchronization points are the ones listed above.** `.item()`, `.cpu()`, `.numpy()`, `print(tensor)` and `if tensor:` all wait for the GPU. So do operations whose *output size* depends on the data, such as `torch.nonzero`: the host cannot allocate the result until it knows how many elements there will be, and PyTorch's documentation notes that `nonzero` on a CUDA tensor synchronizes. A training loop that logs `loss.item()` every step pays a round trip every step.

**Timing needs a synchronize.** Wrapping a stopwatch around PyTorch GPU code measures the launches, not the work, exactly as module 2 showed for CuPy. Call `torch.cuda.synchronize()` before reading the clock, or use `torch.cuda.Event(enable_timing=True)` pairs, or `torch.utils.benchmark`, which handles both for you.

**The caching allocator avoids `cudaMalloc`.** Allocating device memory through the driver is slow, and the CUDA Programming Guide lists device memory allocation among the operations that can force streams to synchronize. PyTorch therefore allocates large blocks once and hands out pieces of them itself. A freed tensor's memory goes back to PyTorch's cache, not to the driver. This is why `nvidia-smi` shows PyTorch holding memory that no tensor is using: `torch.cuda.memory_allocated()` reports what tensors occupy, `torch.cuda.memory_reserved()` what the cache holds, and `torch.cuda.empty_cache()` returns unused cached blocks to the driver. CuPy's memory pool, which the `x * a` measurement above used, does the same job.

**Pinned memory and `non_blocking`.** `tensor.pin_memory()` copies a CPU tensor into pinned memory, `DataLoader(pin_memory=True)` does it for every batch, and `x.to("cuda", non_blocking=True)` from a pinned tensor queues the copy asynchronously, like `set(..., stream=s)` above. From pageable memory the copy is staged and cannot overlap, just as measured here.

**`torch.compile` and Triton.** `torch.compile` traces a model into a graph of operations, and its default backend (TorchInductor) generates GPU kernels for it, written in **Triton**. The main win is fusion: chains of elementwise operations and reductions become single kernels, which removes both the launches and the round trips through memory measured in the ten-step experiment. Its `mode="reduce-overhead"` option also captures the result in CUDA graphs, to remove the launch overhead that remains. A graph replays fixed kernels on fixed memory addresses, so this mode suits calls whose shapes stay the same from one call to the next. Module 9's fused softmax and this module's launch measurements are the two halves of why `torch.compile` speeds models up.

Triton itself is a language for writing GPU kernels in Python, and its programming model sits one level above CUDA's. A Triton program describes the work of one **block** of the output, a tile, using whole-tile operations: load a tile, multiply tiles, reduce along an axis, store a tile. You never write `threadIdx`. The compiler decides how the tile maps onto threads and warps, and Triton's own documentation lists memory coalescing, shared-memory management and scheduling within an SM as things it automates, while scheduling across SMs (the grid) stays with you. Those are the subjects of modules 3, 5, 6 and 10. A Triton kernel does not make them go away; it makes a compiler handle them, and when a Triton kernel is slow, the reasons are the ones this course has measured.

## Where this course stops

Three large topics sit just past this module, and each deserves its own study rather than a paragraph:

- **Multiple GPUs.** Servers link GPUs with **NVLink**, a direct GPU-to-GPU interconnect much faster than PCIe, and libraries such as **NCCL** implement the collective operations (all-reduce, all-gather) that data-parallel and tensor-parallel training depend on. The model-optimization course's distributed-inference module picks up from here.
- **Unified memory.** `cudaMallocManaged` gives one pointer that is valid on both host and device, and the driver migrates pages between them on demand. It is convenient, but every migration is a PCIe transfer with the costs measured above.
- **Tools and libraries.** Nsight Systems, named in module 11, draws the actual stream timeline of a program, and it is the tool for checking that your copies and kernels really overlap. CUTLASS and cuBLAS show what the tiling of module 10 becomes at full strength, and the Triton tutorials are the natural next step for writing fused kernels yourself.

The final test, module 13, covers the whole course. Before it, make sure you can explain each number in this module: why a copy has a fixed cost, why pageable copies run at about half speed, why chunked copies in one stream do not overlap, and why a loop that calls `.item()` every step leaves the GPU idle.
