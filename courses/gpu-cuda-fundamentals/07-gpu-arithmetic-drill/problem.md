# GPU Arithmetic Drill

Almost every performance argument in this course has been a short calculation: divide the elements by the block size, count the sectors a warp touches, find the bank a word lands in, take the minimum of four occupancy limits, divide bytes by bandwidth. None is hard. What makes them useful is speed. Looking at a kernel and saying at once "that column read is a 32-way conflict" or "that launch can't beat 160 µs" is what lets you decide what to measure, and notice when a measurement makes no sense. This drill makes those calculations automatic.

Each round deals 12 prompts, with new numbers every time, in four minutes. Aim for 80% correct, then for speed. Work in your head or on scrap paper; the point is that you *could* do it without a calculator.

## What you will practice

Every formula below was derived in an earlier module; the reminder is here so the drill is self-contained.

**Launch arithmetic (module 2).** The blocks needed for $n$ elements at $b$ threads per block are $\lceil n/b \rceil$, computed as `(n + b - 1) / b`. The global index is `blockIdx.x * blockDim.x + threadIdx.x`.

**Warps (module 3).** A block's threads are ordered with `x` fastest, linear index $x + y \cdot D_x$, and cut into warps of 32: thread $t$ is in warp $\lfloor t/32 \rfloor$, lane $t \bmod 32$.

**Sectors (module 5).** Global memory is read in **sectors**, aligned 32-byte pieces; a warp's load costs as many sectors as its 32 addresses fall into. The drill's strided prompts have lane $l$ read the 4-byte float at element $l \cdot s$, from an array aligned to 128 bytes.

Before opening it: how many sectors does that load touch, as a function of the stride $s$?

> **Derivation (sectors at stride s):** Neighbouring lanes are $4s$ bytes apart, so the 32 addresses span $32 \times 4s = 128s$ bytes starting on a sector boundary. If $s < 8$, the gap $4s$ is less than 32 bytes, so no sector in that span is skipped: $128s / 32 = 4s$ sectors. If $s \ge 8$, the gap is at least a whole sector and every lane lands in its own: 32 sectors, the most a warp-wide float load can touch. So sectors $= \min(4s, 32)$. The warp wants only 128 bytes, so the fraction of fetched bytes it uses is $128 / (32 \cdot \min(4s, 32))$: $1/s$ up to $s = 8$, then stuck at $12.5\%$.

**Banks (module 6).** Shared memory is 32 **banks**, each 4 bytes wide; 4-byte word $w$ lives in bank $w \bmod 32$. When the lanes of a warp ask one bank for $k$ *different* words, the access takes $k$ passes: a **$k$-way bank conflict** (lanes reading the *same* word share it at no cost). For `__shared__ float tile[32][W]`, element `tile[r][c]` is word $rW + c$.

Before opening it: lane $l$ reads the column element `tile[l][c]`. How many ways is the conflict, for a row length $W$?

> **Derivation (column conflict ways):** Lane $l$ reads word $lW + c$, in bank $(lW + c) \bmod 32$. Two lanes $l \ne l'$ hit the same bank exactly when $32$ divides $(l - l')\,W$. Writing $g = \gcd(W, 32)$, that happens when $l - l'$ is a multiple of $32/g$, so each bank that is used receives $g$ lanes, all reading different words (they are in different rows). The conflict is $g$-way. For $W = 32$, $g = 32$: the whole column is in one bank, a 32-way conflict. For $W = 33$, $g = 1$: padding each row by one word makes the column conflict-free. Since $32 = 2^5$, $g$ is simply the largest power of two (up to 32) that divides $W$.

**Occupancy (module 3).** On compute capability 7.5, resident blocks per SM are the minimum of $\lfloor 1024 / T \rfloor$, 16, and $\lfloor 65{,}536 / (R \cdot T) \rfloor$ for $R$ registers per thread and $T$ threads per block; resident warps are that times $T/32$. The drill uses register counts that are multiples of 8 and blocks of at least 128 threads, where this simple rule gives exactly what the hardware's finer allocation does (module 3's Theory tab has the finer rule).

**Time floors (module 1).** A kernel that must move $B$ bytes cannot finish in less than $B$ divided by the memory bandwidth. An elementwise float32 kernel with $k$ inputs and one output moves $4(k + 1)$ bytes per element. A useful shortcut: bytes in MB divided by bandwidth in GB/s gives milliseconds, so 48 MB at 300 GB/s is $0.16$ ms $= 160$ µs.

**Arithmetic intensity and the ridge point (module 1).** Intensity is FLOPs per byte moved to or from DRAM; for that elementwise kernel with $f$ FLOPs per element it is $f / (4(k+1))$. The ridge point is peak FLOP/s divided by peak bytes/s: TFLOP/s $\times 1000$ / GB/s. Below the ridge, a kernel is memory-bound whatever its arithmetic.

## How to work

Before typing anything, say which of the calculations above the prompt is: most of the speed comes from recognizing the shape instantly. Then check the instructions line for rounding. Counts, indices, sectors, banks and warps are exact integers. Run times want the nearest microsecond (within 3%), intensities two decimals, ridge points one decimal.

When you miss one, read the explanation, which shows the arithmetic, and find the step that went wrong. The common slips are dividing where you should round up, counting blocks where the question asked for warps, and, for banks, forgetting that lanes reading the *same* word do not conflict.
