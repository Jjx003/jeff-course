# Compare your reasoning

These are example answers. A different recommendation can be defensible if you state what you are optimizing and what would make you reconsider. Open only the case you attempted.

<details>
<summary>A · Memory, capacity and a suspicious dashboard</summary>

**Count only the bytes available for the cache.** Subtract the fixed costs once per device, not once per conversation. That leaves 24 − 12 − 4 = 8 GiB.

One conversation at peak length uses 2,048 × 128 = 262,144 KiB, or a quarter of a GiB. Forty need 10 GiB. We are short by 2 GiB. The theoretical limit is 8 ÷ 0.25 = 32 full conversations, with no spare cache space.

I would queue requests above a measured safe limit if preserving long conversations matters most. That makes some people wait. If concurrency matters more, shorten the context or use another device. Shortening can lose useful history; another device costs money. Neither peak throughput nor latency follows from memory alone.

**After the change:** 1,536 × 128 = 196,608 KiB per conversation. Forty use 7.5 GiB. That fits on paper, leaving 0.5 GiB for any cache overhead. A reported 5 GiB is only two thirds of the expected cache.

For example, the requests might have averaged only 1,024 **resident** tokens, or the dashboard might omit some allocations. Replay a controlled workload. At the same instant, record the number of active sequences, actual cached token counts, allocated cache blocks and the dashboard value. If 61,440 tokens are resident but the chart counts only 5 GiB, average length cannot explain the gap. Check what the chart includes before increasing capacity.

Finally benchmark time to first token and time between tokens at realistic arrival rates. Inspect slow requests as well as averages: a queue can fit in memory while customers wait too long.

</details>

<details>
<summary>B · Who improved and what would count as new evidence?</summary>

**Use the paired changes.** Twelve gains minus eight losses gives four extra successes on 100 requests: a gain of four percentage points. Twenty requests changed outcome. Neither the net gain nor the total tells us who benefited.

**After the change:** locked-account success fell from 18/20 to 14/20, or 90% to 70%. Subtract those successes from each total to recover the other group:

| Requests | Current | Candidate |
|---|---:|---:|
| Locked account | 18/20 | 14/20 |
| Other | (80 − 18)/80 = 77.5% | (84 − 14)/80 = 87.5% |

The eight gains **net** on other requests offset four losses **net** on the priority group. We cannot infer the exact number of individual switches within either group from these totals.

I would hold the rollout. Twenty priority examples give an uncertain estimate, and choosing the winner on the evaluation set makes the result optimistic. That set is now development data.

Freeze the candidate and success criteria. Sample fresh requests, keeping near-duplicates and requests from the same case together. Include enough locked-account cases to measure a meaningful drop. Compare the same requests under both systems with reviewers blinded to system identity. Report paired changes and uncertainty by group, and latency under comparable load. If sampling groups at different rates, weight them back to real traffic proportions for the overall estimate.

Before seeing results, agree with the team on how much risk to the priority group is tolerable and how long users can wait. I would reconsider if the new evidence rules out an unacceptable drop, the improvement elsewhere holds up, and latency meets that budget.

</details>
