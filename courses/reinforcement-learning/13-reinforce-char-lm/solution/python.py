"""A language model as a policy: REINFORCE on a character bigram table.

The "model" is a (27, 26) table of logits: one row per context (row 0 =
start of sequence, row 1+i = "previous letter was i"), one column per next
letter. Generating text IS running a policy in an MDP whose states are
contexts and whose actions are letters. The reward only arrives when the
whole string exists — exactly the setup RLHF faces.

The reward here scores how English-like the letter transitions are (built
by counting bigrams in a small word list). Fill in the two TODO blocks,
then Run: the sample feed starts as keyboard mash and turns into
pronounceable pseudo-words in front of you.

Stdout is graded (telemetry ignored); stderr is progress chatter.
"""

import json
import sys

import numpy as np

SEED = 13
VOCAB = "abcdefghijklmnopqrstuvwxyz"
V = len(VOCAB)
LENGTH = 8
LR = 0.5
BATCH = 32
ITERS = 200
SAMPLE_EVERY = 10


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ══════════════════ REWARD MODEL (provided — skim, don't edit) ════════════════

WORDS = """
the and for are but not you all any can had her was one our out day get has him
his how man new now old see two way who boy did its let put say she too use that
with have this will your from they know want been good much some time very when
come here just like long make many more only over such take than them well were
what work year back call came each even find give hand high keep last late left
life little live look made most move must name need next open other part people
place right same seem show small sound still story their there these thing think
three under water where which while world would write about after again against
along always animal another answer around because before below between both
carry change children city close country earth every example fathom follow food
form found great group grow hard head hear help home house idea important large
learn letter light line list mother mountain near never night number often paper
pattern picture plant point question quick river said school second sentence set
should side small sometimes soon spell start state stop study such sure tell
through together took tree turn until walk watch white whole word young
""".split()


def build_bigram_scores():
    """S[ctx, next] in [0, 1]: how common that transition is in real words."""
    counts = np.zeros((V + 1, V))
    for word in WORDS:
        ctx = 0
        for ch in word:
            j = VOCAB.index(ch)
            counts[ctx, j] += 1
            ctx = j + 1
    row_max = counts.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    return counts / row_max


SCORES = build_bigram_scores()


def sequence_reward(seq):
    """Mean transition score of one generated sequence (list of indices)."""
    ctx = 0
    total = 0.0
    for a in seq:
        total += SCORES[ctx, a]
        ctx = a + 1
    return total / len(seq)


def softmax(v):
    z = v - v.max()
    e = np.exp(z)
    return e / e.sum()


def decode(seq):
    return "".join(VOCAB[a] for a in seq)


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def sample_sequence(logits, rng):
    """Autoregressive sampling: one letter at a time, each conditioned on
    the previous one.

    TODO 1: start with ctx = 0 (the BOS row). For each of LENGTH steps:
    p = softmax(logits[ctx]), draw a with rng.choice(V, p=p), append it,
    and set ctx = a + 1. Return the list of indices.
    """
    ctx = 0
    seq = []
    for _ in range(LENGTH):
        p = softmax(logits[ctx])
        a = int(rng.choice(V, p=p))
        seq.append(a)
        ctx = a + 1
    return seq


def reinforce_step(logits, batch, rewards):
    """One REINFORCE update on the logits table, in place.

    TODO 2: whiten the batch rewards into advantages

        adv = (rewards - mean(rewards)) / (std(rewards) + 1e-8)

    (the mean is the baseline; the std keeps the step size meaningful even
    when all rewards are numerically close, which they are early on). Then
    for every sequence walk its context chain again (ctx starts at 0,
    becomes a+1 after each letter) and accumulate, for each step with
    p = softmax(logits[ctx]):

        grad[ctx] += (onehot(a) - p) * that_sequence's_adv

    and apply logits += LR * grad / len(batch).

    (onehot(a) - p) is d log pi(a|ctx) / d logits[ctx] — the same softmax
    gradient you used on CartPole, one table row at a time. Sequences that
    beat the baseline pull their own transitions up; the rest push down.
    """
    rewards = np.asarray(rewards, dtype=float)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    grad = np.zeros_like(logits)
    for seq, adv in zip(batch, advantages):
        ctx = 0
        for a in seq:
            p = softmax(logits[ctx])
            row = -p
            row[a] += 1.0
            grad[ctx] += row * adv
            ctx = a + 1
    logits += LR * grad / len(batch)


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def main():
    rng = np.random.default_rng(SEED)
    viz(t="run", env="charlm", vocab=VOCAB, length=LENGTH)

    print("=== REINFORCE on a character bigram policy ===")
    print(f"vocab: {V} letters   sequence length: {LENGTH}   batch: {BATCH}   iterations: {ITERS}")

    # Unit checks: exact behaviour on rigged tables.
    rigged = np.zeros((V + 1, V))
    rigged[:, 0] = 50.0  # everything screams 'a'
    forced = sample_sequence(rigged, np.random.default_rng(0))
    print(f"sampling follows the logits: {decode(forced) == 'a' * LENGTH}")

    toy = np.zeros((V + 1, V))
    reinforce_step(toy, [[0] * LENGTH, [1] * LENGTH], [1.0, 0.0])
    print(f"above-baseline sequences push their logits up: {toy[0, 0] > 0.0 and toy[0, 1] < 0.0}")
    # Both toy sequences start from the same BOS row with opposite advantages,
    # so if the whole batch's gradient is computed before any of it is applied,
    # their pushes on every OTHER letter cancel exactly.
    one_update = bool(np.abs(toy[0, 2:]).max() < 1e-12 and abs(toy[0, 0] + toy[0, 1]) < 1e-12)
    print(f"the batch gradient is computed first, then applied once: {one_update}")

    logits = np.zeros((V + 1, V))
    first_reward = None
    mean_r = 0.0
    for it in range(1, ITERS + 1):
        batch = [sample_sequence(logits, rng) for _ in range(BATCH)]
        rewards = [sequence_reward(seq) for seq in batch]
        reinforce_step(logits, batch, rewards)

        mean_r = float(np.mean(rewards))
        if first_reward is None:
            first_reward = mean_r
        viz(t="metric", s="mean reward", x=it, y=round(mean_r, 4))
        if it == 1 or it % SAMPLE_EVERY == 0:
            best = int(np.argmax(rewards))
            viz(t="sample", step=it, text=decode(batch[best]), reward=round(rewards[best], 3))
            viz(t="sample", step=it, text=decode(batch[0]), reward=round(rewards[0], 3))
        if it % 50 == 0:
            log(f"iteration {it}/{ITERS}: mean reward {mean_r:.3f}")

    viz(t="policy", kind="bigram", vocab=VOCAB, length=LENGTH,
        logits=[[round(float(x), 3) for x in row] for row in logits])

    final_batch = [sample_sequence(logits, rng) for _ in range(64)]
    final_rewards = [sequence_reward(s) for s in final_batch]
    final_mean = float(np.mean(final_rewards))
    log(f"final mean reward over 64 samples: {final_mean:.3f} (first iteration: {first_reward:.3f})")
    for s in sorted(final_batch, key=sequence_reward, reverse=True)[:5]:
        log(f"  sample: {decode(s)}  ({sequence_reward(s):.3f})")
    viz(t="note", text=f"final mean reward {final_mean:.2f} vs {first_reward:.2f} untrained")

    print(f"final mean reward at least doubled the untrained one: {final_mean > 2 * first_reward}")
    print(f"final mean reward above 0.45: {final_mean > 0.45}")

    print()
    all_ok = (
        decode(forced) == "a" * LENGTH
        and toy[0, 0] > 0.0
        and toy[0, 1] < 0.0
        and one_update
        and final_mean > 2 * first_reward
        and final_mean > 0.45
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
