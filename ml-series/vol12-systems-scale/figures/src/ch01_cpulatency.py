"""Chapter 1: the memory hierarchy of an ordinary CPU, measured.

Average time per dependent load ("pointer chasing") as the working set
grows.  Each step of the chase reads a pointer stored in a 64-byte node and
the nodes are linked in a random cyclic order, so the processor can neither
predict nor overlap the loads: every step pays the full latency of whichever
level of the hierarchy holds the data.

The numbers below were measured with the C program in BENCH (gcc -O2) on the
virtual machine that built this book (4 cores of an Intel Xeon reported at
2.30 GHz; L1d 48 KiB and L2 2 MiB per core), as the minimum of two runs.
Run `python3 ch01_cpulatency.py --measure` to re-measure on your machine
(needs gcc; takes a few minutes).
"""
import sys, pathlib, subprocess, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

BENCH = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef struct node { struct node* next; char pad[56]; } node;
static double now(){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec;}
int main(){
  srand(12345);
  for(double kb=4; kb<=1024*1024*1.0; kb*=1.414213562){
    size_t n = (size_t)(kb*1024/sizeof(node)); if(n<2) n=2;
    node* a = aligned_alloc(4096, ((n*sizeof(node)+4095)/4096)*4096);
    size_t* p = malloc(n*sizeof(size_t));
    for(size_t i=0;i<n;i++) p[i]=i;
    for(size_t i=n-1;i>0;i--){ size_t j = ((size_t)rand()*RAND_MAX + rand()) % (i+1); size_t t=p[i];p[i]=p[j];p[j]=t;}
    for(size_t i=0;i<n;i++) a[p[i]].next = &a[p[(i+1)%n]];
    node* q=&a[p[0]];
    size_t steps = 20000000; if (kb>65536) steps=5000000;
    for(size_t i=0;i<n && i<steps;i++) q=q->next;
    double best=1e9;
    for(int r=0;r<3;r++){ double t0=now(); for(size_t i=0;i<steps;i++) q=q->next; double t1=now(); double ns=(t1-t0)/steps*1e9; if(ns<best) best=ns;}
    printf("%.1f %.3f %p\n", kb, best, (void*)q);
    free(a); free(p);
  }
}
"""

KIB = [4, 5.7, 8, 11.3, 16, 22.6, 32, 45.3, 64, 90.5, 128, 181, 256, 362, 512, 724.1,
       1024, 1448.2, 2048, 2896.3, 4096, 5792.6, 8192, 11585.2, 16384, 23170.5, 32768,
       46340.9, 65536, 92681.9, 131072, 185364, 262144, 370728, 524288, 741455, 1048576]
NS = [1.29, 1.31, 1.30, 1.30, 1.30, 1.29, 1.29, 1.33, 4.66, 4.66, 4.67, 4.66, 4.66, 4.67,
      5.19, 5.07, 5.35, 8.66, 18.76, 31.45, 34.05, 34.59, 35.37, 38.37, 44.31, 61.53,
      70.53, 122.36, 144.17, 149.81, 150.48, 152.85, 155.14, 160.13, 167.91, 179.63, 188.11]

if "--measure" in sys.argv:
    with tempfile.TemporaryDirectory() as d:
        src = pathlib.Path(d) / "chase.c"
        src.write_text(BENCH)
        subprocess.run(["gcc", "-O2", "-o", f"{d}/chase", str(src)], check=True)
        out = subprocess.run([f"{d}/chase"], capture_output=True, text=True, check=True).stdout
    rows = [l.split() for l in out.strip().splitlines()]
    KIB = [float(r[0]) for r in rows]
    NS = [float(r[1]) for r in rows]

lm.setup(accent="424949")
kib = np.array(KIB)
ns = np.array(NS)
fig, ax = lm.figure("text", aspect=0.56)
bands = [(2, 48, "L1\n48 KiB", lm.BLUE), (48, 2048, "L2\n2 MiB", lm.GREEN),
         (2048, 32768, "shared\nL3", lm.WARN), (32768, 2.2e6, "main memory\n(DRAM)", lm.CORAL)]
for lo, hi, lab, col in bands:
    ax.axvspan(lo, hi, color=col, alpha=0.08, lw=0)
    ax.text(np.sqrt(lo * hi), 420, lab, ha="center", va="top", fontsize=7.6, color=col)
ax.plot(kib, ns, color=lm.ACCENT, lw=1.7, zorder=3)
ax.plot(kib, ns, "o", ms=2.8, color=lm.ACCENT, mec="white", mew=0.4, zorder=4)
for x, txt, dx, dy in [(16, "~1.3 ns", 0, 1.9), (256, "~4.7 ns", 0, 1.9),
                       (6000, "~35 ns", 0, 1.9), (262144, "~150 ns", 0, 0.45)]:
    y = np.interp(np.log(x), np.log(kib), ns)
    ax.text(x, y * dy, txt, ha="center", va="center", fontsize=7.8, color=lm.INK)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ticks = [4, 64, 1024, 16384, 262144, 1048576]
ax.set_xticks(ticks)
ax.set_xticklabels(["4 KiB", "64 KiB", "1 MiB", "16 MiB", "256 MiB", "1 GiB"])
ax.set_yticks([1, 3, 10, 30, 100, 300])
ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
ax.minorticks_off()
ax.set_xlim(3, 1.6e6)
ax.set_ylim(0.8, 450)
ax.set_xlabel("size of the data being chased (working set)")
ax.set_ylabel("time per dependent load (ns)")
lm.save(fig, __file__, "ch01_cpulatency")
