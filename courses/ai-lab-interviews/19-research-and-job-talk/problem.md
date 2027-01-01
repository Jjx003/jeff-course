# Research Discussion and the Job Talk

A research discussion asks you to explain the reasoning behind your work, not only its results. Four questions are especially useful to prepare:

- Why did you choose *this* problem?
- What did you believe before, and what do you believe now?
- What would you do differently?
- What would you do next?

The same questions suit a paper, an internal system, or a substantial personal project.

## If you do not have publications

This module still applies, and the format is friendlier than people expect. The question becomes *"tell me about the hardest technical thing you have built"*, and the same four questions follow.

Describe a decision you made, the alternatives you rejected, the evidence that settled it, and what you would change.

## Optional: build something small to discuss

If you have no project you can defend, extend your [Byte-Level BPE lab](/tracks/ai-lab-interviews/problems/byte-level-bpe). It runs on a CPU with the standard library. This is a small portfolio experiment, not a novel research result, and you should describe it that way.

**Question:** with the amount of training text and the vocabulary size held fixed, how much does a tokenizer lose when its training text comes from a different domain?

**Before running anything,** write down your prediction and the settings below. Then:

1. **Collect two domains**, such as English prose and Python code. Aim for at least 20 UTF-8 files each, saved as `.txt` in `data/prose` and `data/code`. Use text you may share, remove duplicates, and record its source and licence.
2. **Copy your lab functions** into `bpe.py`. Keep the lab's tests passing.
3. **Save this as `experiment.py`** and run it with `python experiment.py`.

```python
import random
from pathlib import Path
from bpe import train_bpe, encode, decode

BUDGET, VOCAB, SPLITS = 50_000, 512, 5   # training bytes, ids, file splits

def load(folder):
    return [p.read_bytes().decode("utf-8") for p in sorted(Path(folder).rglob("*.txt"))]

def split(docs, seed):
    docs = docs[:]
    random.Random(seed).shuffle(docs)
    k = max(1, len(docs) // 5)
    return "\n".join(docs[k:]), docs[:k]          # training text, held-out files

def cut(text, n):
    raw = text.encode("utf-8")
    assert len(raw) >= n, "not enough training text"
    return raw[:n].decode("utf-8", errors="ignore")

def bytes_per_token(docs, merges, vocab):
    n_bytes = n_tokens = 0
    for doc in docs:
        ids = encode(doc, merges)
        assert decode(ids, vocab) == doc          # lossless on every file
        n_bytes += len(doc.encode("utf-8"))
        n_tokens += len(ids)
    return n_bytes / n_tokens

prose, code = load("data/prose"), load("data/code")
print("split,trained_on,prose_heldout,code_heldout")
for seed in range(SPLITS):
    prose_train, prose_test = split(prose, seed)
    code_train, code_test = split(code, seed)
    half = BUDGET // 2
    conditions = {
        "prose": cut(prose_train, BUDGET),
        "code": cut(code_train, BUDGET),
        "mixed": cut(prose_train, half) + cut(code_train, half),
    }
    for name, text in conditions.items():
        merges, vocab = train_bpe(text, VOCAB)
        assert len(vocab) == VOCAB, "stopped early: sizes differ"
        scores = [bytes_per_token(d, merges, vocab) for d in (prose_test, code_test)]
        print(f"{seed},{name},{scores[0]:.3f},{scores[1]:.3f}", flush=True)
```

Higher bytes per token means fewer tokens for the same text. With no merges the score is exactly 1.0, which is your baseline.

| Design choice | What it rules out |
|---|---|
| Same training bytes and final vocabulary | One tokenizer winning because it had more text or more merges |
| Whole files held out | Scoring text that the tokenizer trained on |
| Every tokenizer scored on both domains | Mistaking "code compresses differently" for a training effect |
| Mixed training at the same total budget | Crediting the mix for extra text |
| Five file splits | Trusting one lucky split. Training is deterministic, so rerunning one split adds nothing |

Compare tokenizers **within a held-out column**, not across columns. Report all five splits, including any that disagree with your prediction. The splits reuse files, so they show sensitivity to the split; they are not five independent experiments.

If you change settings after seeing held-out scores, say so and test the final choice on new files. The tips tab has a README outline, resume wording and likely follow-up questions.

## Worked example: answering "how do you know?"

Suppose you added a cache to a service and p99 latency (the time that 99% of requests beat) fell from 1.2 s to 340 ms. The interviewer asks, *"How do you know the cache caused that?"*

1. **State the observation.** Latency fell by about 72% after the release.
2. **Name another explanation.** Traffic may also have fallen that week.
3. **Say what you checked.** "We replayed the same requests at the same rate, with the cache on and off. Most of the improvement remained."
4. **State the limit.** "The replay used one region, so I would not claim the same gain elsewhere."

If you never ran the replay, change step 3: "We did not separate those causes. I would replay a fixed set of requests with the cache on and off." That answer is honest and still shows how you reason. The numbers here are invented; use only results and checks from your own work.

To practise, write one claim from your project, one rival explanation, and the evidence that separates them. Then explain it aloud to someone who will ask follow-ups. Reading the example is not a substitute for that exchange.

## Choosing where to start

Your interviewer may have had little time to read your CV. Use the first two minutes to explain what you work on and why it is relevant to this role.

The same work can honestly be introduced as "efficiency of language models", "how tokenization affects downstream behavior", or "building evaluation infrastructure". Lead with the part closest to the team's work, and keep the facts the same in every version.

## What gets asked

- Tell me about a project you are proud of. (Expect 10–30 minutes on it.)
- Why did you work on this rather than something else?
- What was the hardest part? What surprised you?
- What is the weakness of this work?
- If you had six more months, what would you do?
- I see you also worked on X — tell me about that.
- What do you want to work on next, and why here?
