# Deeper: Pinned Memory, Stream Dependencies, Graphs and Timing

The main article used streams in their simplest form: independent queues, each carrying one chunk from start to finish. Real pipelines need more. One stream's kernel has to wait for another stream's copy, some work is more urgent than other work, and a sequence of launches is worth recording once and replaying. This page covers the machinery behind those needs, what pinning actually changes, and how to measure host-side costs without fooling yourself.

## What pinning actually changes

Every address your program uses is virtual. The CPU translates it through **page tables**, maintained by the operating system, into a physical address in RAM. The operating system can rewrite a page-table entry at any time: to move a page, to compress it, or to write it to disk and give the RAM to someone else. The CPU always goes through the tables, so it never notices.

The GPU's copy engines do not use the CPU's page tables. A DMA transfer is programmed with *physical* addresses and then runs on its own, taking milliseconds for a large copy, with no CPU involvement. If the operating system moved a page in the middle, the engine would read or write whatever now occupies that RAM. Pinning is the operating system's promise that this will not happen: the pages stay resident at fixed physical addresses until they are unpinned.

There are two ways to get pinned memory:

- **Allocate it pinned.** `cudaHostAlloc` (in CuPy, `cp.cuda.runtime.hostAlloc`, which the pinned memory pool calls for you) returns fresh page-locked memory. This is what `cupyx.empty_pinned` gives you.
- **Pin memory you already have.** `cudaHostRegister` (CuPy exposes it as `cp.cuda.runtime.hostRegister`) page-locks an existing allocation in place, for example a large NumPy array you did not create yourself. It has the same costs as allocating pinned memory, and the memory must be unregistered before it is freed.

`cudaHostAlloc` also takes flags that change what the memory can do. Two are worth knowing by name. **Mapped** memory (`cudaHostAllocMapped`) can be read by a kernel directly, through a device pointer that refers to host RAM. There is no copy, but every access the kernel makes crosses PCIe, so it only makes sense for data read once. **Write-combined** memory (`cudaHostAllocWriteCombined`) is not cached by the CPU. The CUDA C++ Programming Guide describes it as potentially faster to transfer across PCIe, and as very slow for the CPU to read, so it is suited only to buffers the host writes and the device reads.

### How the fixed cost and link rate were fitted

The transfer sweep timed one synchronized copy of each size, taking the median of up to 400 repetitions, and fitted $t(n) = t_0 + n/B$ to the 17 points. An ordinary least-squares fit on the times would let the 256 MB point (21 ms) outweigh the 4 KB point (29 µs) a thousandfold, and $t_0$ would come out as noise. The script instead minimizes *relative* error: it divides every equation $t_0 + n/B = t_i$ by $t_i$, which makes each point count equally, and solves the resulting linear least-squares problem for $t_0$ and $1/B$. The same fit gave $t_0$ between 26 and 38 µs for every combination of direction and memory type across four runs, which is why the main article treats the fixed cost as about 30 µs regardless.

## Dependencies between streams: events

Streams are independent by default, which is what lets them overlap. Sometimes you need exactly one ordering between them and no more: a kernel in a compute stream must not start until a copy in a copy stream has finished, while everything else in the two streams stays free to overlap.

An **event** is a marker placed in a stream. It *completes* when the stream reaches it, meaning all work issued to that stream before the marker has finished. Another stream can be told to wait for an event, and that wait happens on the GPU: the host call returns immediately, and the waiting stream simply does not start its next item until the event has completed.

| CUDA runtime | CuPy |
|---|---|
| `cudaEventRecord(ev, stream)` | `ev = stream.record()` (or `ev.record(stream)`) |
| `cudaStreamWaitEvent(stream, ev)` | `stream.wait_event(ev)` |
| `cudaEventSynchronize(ev)` | `ev.synchronize()` (the host waits) |

A two-stream copy-then-compute dependency looks like this, where `h` is a pinned array, `x` a device array of the same size and `step` the `x[i] = a * x[i] + b` kernel:

```python
copy_s = cp.cuda.Stream(non_blocking=True)
compute_s = cp.cuda.Stream(non_blocking=True)

x.set(h, stream=copy_s)           # the copy is queued on copy_s
ready = copy_s.record()           # an event: "everything before this point on copy_s"
compute_s.wait_event(ready)       # compute_s may not run past here until ready fires
with compute_s:
    step(((n + 255) // 256,), (256,), (x, np.int32(n), np.float32(2.0), np.float32(0.0)))
compute_s.synchronize()
```

Without the `wait_event` line, the kernel would be free to start before the copy finished, and would read whatever `x` held before. The tips page shows what that looks like when it happens by accident.

### Operations that synchronize streams on their own

Some operations order streams whether you ask them to or not. The CUDA C++ Programming Guide lists them under implicit synchronization: two commands from different streams cannot run concurrently if the host issues any of the following between them: a page-locked host memory allocation, a device memory allocation, a device memory set, a copy between two addresses in the same device memory, any command to the legacy default stream, or a change to the L1/shared-memory configuration.

That list explains several design decisions you have met. Frameworks keep caching allocators (CuPy's memory pool, PyTorch's caching allocator) partly so that allocating a tensor inside a loop does not call `cudaMalloc` and serialize the streams. Pipelines allocate their pinned buffers before the loop, not inside it. And the pitfall in the main article, a stray call on the default stream, is the fifth item.

## Stream priorities

A stream can be created with a priority: `cp.cuda.Stream(non_blocking=True, priority=p)`, where **lower numbers mean higher priority**. The valid range depends on the device. The measurement script asked for priorities of −100 and +100 and read back what it was given: −5 and 0. So on the reference card, 0 is the lowest priority (and the default) and −5 the highest.

The CUDA C++ Programming Guide states the rule as: at runtime, pending work in higher-priority streams takes preference over pending work in low-priority streams. It is a scheduling preference about which waiting blocks get onto the SMs next, not a way to make any kernel faster. The typical use is a small latency-sensitive kernel, such as the next decode step of a server, issued alongside large background work, so that the small kernel's blocks do not queue behind thousands of the background kernel's blocks.

## The per-thread default stream

The legacy default stream is one queue shared by every host thread of a process, and it synchronizes with every blocking stream. A multithreaded host program that uses it from several threads serializes all of them. CUDA offers an alternative: a **per-thread default stream**, one per host thread, selected in CUDA C++ by compiling with `nvcc --default-stream per-thread` (or by defining `CUDA_API_PER_THREAD_DEFAULT_STREAM` before including the CUDA headers). Per-thread default streams do not synchronize with each other.

They are not non-blocking, though: a per-thread default stream still synchronizes with the legacy default stream. CuPy exposes it as `cp.cuda.Stream.ptds`, so the measurement script ran the same experiment as in the main article with it. The spinning kernel went on the per-thread default stream, then an empty kernel on the legacy default stream, and the empty kernel waited 46 ms for the spin to finish, exactly as with an ordinary blocking stream. If you need a stream that ignores the legacy default stream, only `non_blocking=True` gives you that.

## CUDA graphs: define, instantiate, launch

A **CUDA graph** is a set of GPU operations (kernel launches, copies, memory sets, event waits and host callbacks) together with the dependencies between them, stored as nodes and edges. The CUDA C++ Programming Guide splits working with graphs into three phases:

1. **Definition.** Build the graph, either through the explicit graph API (`cudaGraphAddKernelNode` and friends) or by **stream capture**: `cudaStreamBeginCapture`, issue work to the stream as usual, `cudaStreamEndCapture`. During capture, the work is recorded, not run. The main article's snippet confirmed this: the array was unchanged after capture ended.
2. **Instantiation.** `cudaGraphInstantiate` turns the graph into an *executable graph*. This is where the driver validates the whole graph and does its setup work, once.
3. **Execution.** `cudaGraphLaunch` submits the executable graph to a stream, as many times as you like.

CuPy's `stream.end_capture()` returns a graph that is already instantiated, so `graph.launch(stream=s)` is phase 3 directly. Because setup happens once at instantiation rather than on every launch, replaying is cheap: on the reference card an empty kernel inside a 100-kernel graph cost 0.8–1.1 µs of GPU time, against 2.7 µs launched individually, and a 10-kernel graph cost 5–10 µs of host time to launch, against about 45 µs for the ten separate launches.

The price is rigidity. A kernel node stores its arguments *by value* at capture time, and for a pointer argument that value is the address. Every replay therefore runs the same kernels, with the same launch configurations, on the same buffers. To process new data, you copy it into the captured input buffer and replay. To change a parameter, CUDA provides `cudaGraphExecUpdate` and per-node setters such as `cudaGraphExecKernelNodeSetParams`, which modify an executable graph without rebuilding it, provided its structure is unchanged. A different shape usually means a different grid size, and that means a different graph. This is why `torch.compile`'s CUDA-graph mode suits workloads whose shapes repeat.

Capture has rules. Anything that would make the host wait is illegal while a stream is capturing, including synchronizing the stream, a synchronous copy to the host, or reading a device value into Python. CuPy's documentation warns that CuPy functions which internally need a synchronous transfer raise an exception during capture. Work can span several streams: if a capturing stream records an event and a second stream waits on it, the second stream joins the capture, and its work becomes a parallel branch of the same graph. It must rejoin the origin stream (the origin waits on an event recorded in it) before capture ends.

## Measuring host-side costs honestly

Kernel timings in the labs used GPU events, and module 2 showed why a CPU stopwatch around an asynchronous launch measures only the launch. Host-side costs need more care, because the thing you want to measure is often the interaction between host and GPU.

**GPU events** are timestamps written by the GPU when a stream reaches them. The CUDA Runtime API documentation gives `cudaEventElapsedTime` a resolution of about half a microsecond. Two events bracket everything on their stream between them, *including time the GPU spent idle waiting for the host to issue the next launch*. That is a feature when you want throughput. The ten-step experiment measured 45 µs with events for ten launches on 1,024 elements, while the fused kernel doing the same arithmetic took 4 µs: the events captured the launch rate, not the kernels' own run time.

The whole pattern, as the labs use it:

```python
start, stop = cp.cuda.Event(), cp.cuda.Event()
start.record()
for _ in range(20):
    step(((n + 255) // 256,), (256,), (x, np.int32(n), np.float32(1.0), np.float32(0.0)))
stop.record()
stop.synchronize()                            # wait until the GPU reaches `stop`
ms = cp.cuda.get_elapsed_time(start, stop)    # GPU time between the two, in ms
```

**Wall clock with a synchronize** (`time.perf_counter()` before, a synchronize and `perf_counter()` after) measures what a caller experiences: host overhead, the GPU work and the round trip. For a 20 ms copy, the roughly 28 µs round trip is noise. For a 5 µs kernel it is almost the whole measurement. The transfer sweep used this method on purpose, because a copy's fixed cost is exactly what it wanted to capture.

Whichever you use:

- **Warm up first.** The first launch of a kernel includes compilation and module loading, and the first touch of fresh memory includes page faults. Every measurement in this module ran its operation once untimed.
- **Repeat, and take the median.** Host-side timings on a desktop operating system have outliers (another process, an interrupt, the GPU raising its clock). Across four full runs of the measurement script, most numbers agreed within 10%, but a few (the synchronize round trip, one 256 MB copy) moved by a quarter or more, which is why the main article quotes ranges.
- **Know your driver model.** These numbers were measured under Windows, where the display driver model batches GPU commands before submitting them. Launch and synchronize costs are the numbers most likely to differ on Linux or on another machine.
- **Look at a timeline when the numbers surprise you.** Nsight Systems records every launch, copy and synchronize on every stream against a common clock, and shows at a glance whether two operations you meant to overlap really did.
