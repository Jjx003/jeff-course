# Live mock: defend a decision under changing constraints

Your task is to make a recommendation, then revise it when the interviewer changes one fact. You can do this with a partner or by yourself. Bring the project example and the disagreement story you prepared earlier. Use a timer, one sheet of paper and no notes. A recording is useful but optional.

**Choose one case.** Start with A for engineering or B for research. Save the other for a fresh attempt. Stop before the Deep dive until you have committed to an answer. If you have a partner, give them the prompts and ask them to reveal the follow-ups on schedule.

## Minutes 0–15: make the call

Spend the first two minutes clarifying the goal. Then show your arithmetic, including units. End with a recommendation and a risk.

### A · Can we take the traffic?

A team wants to serve 40 simultaneous conversations on one device. Of 24 GiB of memory, weights use 12 GiB and the runtime reserves 4 GiB for everything except the key–value cache. That cache stores key and value vectors computed for previous tokens so the model can reuse them. Each stored token costs 128 KiB **across all layers**, and each conversation can reach 2,048 tokens including the reply. No cache sharing or compression. Assume each active conversation must stay on the device.

Can we promise this at peak length? If not, offer two ways forward and explain who pays the cost. Use 1 GiB = 1,048,576 KiB.

### B · Should we replace the search system?

A support team counts a search as successful if a useful answer appears in the first three results. On the same 100 requests the current system succeeds on 80 and a candidate on 84. The candidate fixes 12 misses but breaks 8 requests that used to work. It takes twice as long per request. The team cares most about customers getting back into locked accounts.

What improved? What can you say about locked accounts? Choose whether to launch and design one test that could change your decision.

## Minutes 15–25: new information

<details>
<summary>Case A · Open after making your recommendation</summary>

The team agrees to cap the **entire conversation** at 1,536 tokens. A dashboard says the cache takes only 5 GiB for 40 full-length conversations. An engineer claims this proves the system has room to spare. Recalculate. Give two possible reasons for the discrepancy and one measurement that separates them. What else would you test before promising a response time?

</details>

<details>
<summary>Case B · Open after making your recommendation</summary>

Among 20 locked-account requests, the current system gets 18 right and the candidate gets 14 right. Another engineer points to the overall gain and wants to ship. Compute the result on the other 80. Then you learn that the team picked the candidate after trying 15 variants on these same 100 requests. What would you change about the next evaluation?

</details>

## Minutes 25–40: defend your own work

1. Give a two-minute account of one project. What did you personally change, and what did you compare it with?
2. Your interviewer says, “Maybe it only worked because your examples were easier.” Answer from evidence. If you lack that evidence, propose a control and say what outcome would weaken your claim.
3. Describe one real disagreement about a decision. What did the other person want, what did you do, and what would you change now? A class or volunteer project is fine.

## Minutes 40–55: debrief

First give a 60-second recommendation to a teammate who didn't hear the discussion. Then compare your work to the Deep dive and use the rubric in Further reading. Write down the **first** place your reasoning broke and a specific retry date.

The app records a reading completion. It cannot hear, time or grade this conversation. Keep your own evidence, including where a partner had to help.
