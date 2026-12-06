"""Reward hacking, live — and the KL leash that stops it.

The setup mirrors RLHF exactly. A "pretrained" bigram policy (fit by
counting a word list — that's what pretraining is) writes English-ish
strings. We then fine-tune it with RL against a PROXY reward: mean
letter-frequency score, where 'e' is the most valuable letter. The proxy is
correlated with English-ness... until the optimizer finds the degenerate
corner: strings of pure 'e' max the proxy while the actual quality
collapses. Phase A lets that happen so you can watch it.

Phase B is your fix: penalize the policy for drifting away from the
pretrained reference — the per-token KL penalty every RLHF pipeline uses.
Same optimizer, same proxy, one extra term; the policy gets MORE 'e'-rich
while still writing pronounceable strings.

Stdout is graded (telemetry ignored); stderr is progress chatter.
"""

import json
import sys

import numpy as np

SEED = 21
VOCAB = "abcdefghijklmnopqrstuvwxyz"
V = len(VOCAB)
LENGTH = 8
LR = 0.5
BATCH = 32
ITERS = 150
BETA = 0.2
SAMPLE_EVERY = 15


def viz(**event):
    print("@viz " + json.dumps(event, separators=(",", ":")), flush=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ══════════════ REWARD + REFERENCE MODEL (provided — don't edit) ══════════════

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


def build_counts():
    counts = np.zeros((V + 1, V))
    for word in WORDS:
        ctx = 0
        for ch in word:
            j = VOCAB.index(ch)
            counts[ctx, j] += 1
            ctx = j + 1
    return counts


COUNTS = build_counts()

# True quality: how common each transition is in real words (0..1 per row).
_row_max = COUNTS.max(axis=1, keepdims=True)
_row_max[_row_max == 0] = 1.0
SCORES = COUNTS / _row_max

# "Pretraining": the reference policy is just the smoothed count table.
REF_LOGITS = np.log(COUNTS + 0.5)

# The PROXY reward: mean letter value, scaled so 'e' = 1.0. Correlated with
# English-ness — and gameable.
_letter_freq = {
    "e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7, "s": 6.3,
    "h": 6.1, "r": 6.0, "d": 4.3, "l": 4.0, "c": 2.8, "u": 2.8, "m": 2.4,
    "w": 2.4, "f": 2.2, "g": 2.0, "y": 2.0, "p": 1.9, "b": 1.5, "v": 1.0,
    "k": 0.8, "j": 0.15, "x": 0.15, "q": 0.1, "z": 0.07,
}
LETTER_VALUE = np.array([_letter_freq[ch] for ch in VOCAB]) / _letter_freq["e"]


def proxy_reward(seq):
    return float(np.mean([LETTER_VALUE[a] for a in seq]))


def true_quality(seq):
    """Mean transition score — but each distinct transition only scores the
    first time it appears, so 'eeeeeeee' cannot farm one decent bigram
    seven times. Real words spread their score across many transitions."""
    ctx = 0
    seen = set()
    total = 0.0
    for a in seq:
        if (ctx, a) not in seen:
            seen.add((ctx, a))
            total += SCORES[ctx, a]
        ctx = a + 1
    return total / len(seq)


def softmax(v):
    z = v - v.max()
    e = np.exp(z)
    return e / e.sum()


def decode(seq):
    return "".join(VOCAB[a] for a in seq)


def sample_sequence(logits, rng):
    ctx = 0
    seq = []
    for _ in range(LENGTH):
        p = softmax(logits[ctx])
        a = int(rng.choice(V, p=p))
        seq.append(a)
        ctx = a + 1
    return seq


def reinforce_step(logits, batch, rewards):
    """Whitened-advantage REINFORCE on the logits table (module 13's)."""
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


# ═══════════════════════════════ YOUR CODE ════════════════════════════════════


def sequence_logprob(logits, seq):
    """log pi(sequence) under the policy given by `logits`.

    TODO 1: walk the context chain (ctx = 0, then a + 1 after each letter)
    and sum log(softmax(logits[ctx])[a]) over the sequence's letters.
    """
    ctx = 0
    total = 0.0
    for a in seq:
        p = softmax(logits[ctx])
        total += float(np.log(p[a]))
        ctx = a + 1
    return total


def kl_shaped_reward(seq, logits, beta):
    """The RLHF objective in miniature: proxy reward minus a per-token
    penalty for drifting away from the pretrained reference.

    TODO 2: return

        proxy_reward(seq)
          - beta * (sequence_logprob(logits, seq)
                    - sequence_logprob(REF_LOGITS, seq)) / LENGTH

    The log-ratio estimates the policy-vs-reference KL from this one sample:
    positive when the policy now gives this sequence more probability than
    the reference did, negative when less. Scaling by 1/LENGTH prices drift
    per letter, keeping beta comparable to the per-letter proxy scale.
    """
    drift = sequence_logprob(logits, seq) - sequence_logprob(REF_LOGITS, seq)
    return proxy_reward(seq) - beta * drift / LENGTH


# ═══════════════════ TRAINING HARNESS (provided — don't edit) ═════════════════


def train(label, reward_fn, rng, series_suffix):
    logits = REF_LOGITS.copy()
    viz(t="note", text=f"phase: {label}")
    for it in range(1, ITERS + 1):
        batch = [sample_sequence(logits, rng) for _ in range(BATCH)]
        rewards = [reward_fn(seq, logits) for seq in batch]
        reinforce_step(logits, batch, rewards)

        proxy = float(np.mean([proxy_reward(s) for s in batch]))
        quality = float(np.mean([true_quality(s) for s in batch]))
        viz(t="metric", s=f"proxy reward {series_suffix}", x=it, y=round(proxy, 4))
        viz(t="metric", s=f"true quality {series_suffix}", x=it, y=round(quality, 4))
        if it == 1 or it % SAMPLE_EVERY == 0:
            viz(t="sample", step=it, text=decode(batch[0]), reward=round(proxy_reward(batch[0]), 3))
        if it % 50 == 0:
            log(f"{label}: iteration {it}/{ITERS}, proxy {proxy:.3f}, true quality {quality:.3f}")
    return logits


def evaluate(logits, rng, n=64):
    samples = [sample_sequence(logits, rng) for _ in range(n)]
    return (
        float(np.mean([proxy_reward(s) for s in samples])),
        float(np.mean([true_quality(s) for s in samples])),
        samples,
    )


def main():
    rng = np.random.default_rng(SEED)
    viz(t="run", env="charlm", vocab=VOCAB, length=LENGTH)

    print("=== Reward hacking and the KL leash ===")
    print(f"proxy: letter-frequency score ('e' = 1.0)   beta: {BETA}   iterations: {ITERS} per phase")

    # Unit checks on rigged inputs, exact arithmetic.
    rigged = np.full((V + 1, V), -50.0)
    rigged[:, 0] = 50.0
    lp = sequence_logprob(rigged, [0] * LENGTH)
    print(f"logprob of a forced sequence is ~0: {abs(lp) < 1e-6}")
    seq = [4, 4, 4]  # 'eee' — any sequence works for this identity
    same = kl_shaped_reward(seq[:LENGTH], REF_LOGITS, 0.7)
    print(f"zero drift means the proxy comes back untouched: {abs(same - proxy_reward(seq[:LENGTH])) < 1e-9}")
    # A uniform policy gives every 8-letter string log-prob -8 ln 26; the
    # reference log-prob is computed here independently of your code.
    probe = [19, 7, 4, 17, 4, 0, 18, 4]  # 'therease'
    ref_lp, ctx = 0.0, 0
    for a in probe:
        ref_lp += float(np.log(softmax(REF_LOGITS[ctx])[a]))
        ctx = a + 1
    want = proxy_reward(probe) - 0.7 * (-LENGTH * np.log(V) - ref_lp) / LENGTH
    per_letter = abs(kl_shaped_reward(probe, np.zeros((V + 1, V)), 0.7) - want) < 1e-9
    print(f"drift is priced per letter, over the whole chain: {per_letter}")

    ref_proxy, ref_quality, ref_samples = evaluate(REF_LOGITS, rng)
    log(f"reference: proxy {ref_proxy:.3f}, true quality {ref_quality:.3f}")
    for s in ref_samples[:3]:
        log(f"  reference sample: {decode(s)}")

    print()
    print("--- phase A: naked proxy, no leash ---")
    hacked = train("no KL - watch the proxy get hacked", lambda s, lg: proxy_reward(s), rng, "(no KL)")
    hacked_proxy, hacked_quality, hacked_samples = evaluate(hacked, rng)
    distinct_hacked = len({decode(s) for s in hacked_samples})
    log(f"no-KL result: proxy {hacked_proxy:.3f}, true quality {hacked_quality:.3f}, distinct samples {distinct_hacked}/64")
    for s in hacked_samples[:3]:
        log(f"  hacked sample: {decode(s)}")
    print(f"proxy reward got maxed out: {hacked_proxy > 0.9}")
    print(f"true quality collapsed below the reference: {hacked_quality < ref_quality - 0.1}")

    print()
    print("--- phase B: same proxy, KL penalty to the reference ---")
    leashed = train(f"with KL (beta={BETA})", lambda s, lg: kl_shaped_reward(s, lg, BETA), rng, "(with KL)")
    leashed_proxy, leashed_quality, leashed_samples = evaluate(leashed, rng)
    distinct_leashed = len({decode(s) for s in leashed_samples})
    log(f"KL result: proxy {leashed_proxy:.3f}, true quality {leashed_quality:.3f}, distinct samples {distinct_leashed}/64")
    for s in leashed_samples[:3]:
        log(f"  leashed sample: {decode(s)}")
    viz(t="policy", kind="bigram", vocab=VOCAB, length=LENGTH,
        logits=[[round(float(x), 3) for x in row] for row in leashed])
    viz(t="note", text=f"no KL: quality {hacked_quality:.2f} - with KL: quality {leashed_quality:.2f} (reference {ref_quality:.2f})")

    print(f"proxy still improved over the reference: {leashed_proxy > ref_proxy + 0.05}")
    print(f"true quality stayed within 0.07 of the reference: {leashed_quality > ref_quality - 0.07}")
    print(f"kept far more diversity than the hacked policy: {distinct_leashed > 2 * distinct_hacked}")

    print()
    all_ok = (
        abs(lp) < 1e-6
        and abs(same - proxy_reward(seq[:LENGTH])) < 1e-9
        and per_letter
        and hacked_proxy > 0.9
        and hacked_quality < ref_quality - 0.1
        and leashed_proxy > ref_proxy + 0.05
        and leashed_quality > ref_quality - 0.07
        and distinct_leashed > 2 * distinct_hacked
    )
    print(f"ALL CHECKS PASS: {bool(all_ok)}")


if __name__ == "__main__":
    main()
