# Deck: Rapid Fire

Forty-two cards, drawn from the whole course, for practising short technical answers.

Earlier decks introduce the ideas. This one helps you recall them and say them clearly, usually in under thirty seconds.

## How to use it

1. Answer aloud before turning the card.
2. Compare the meaning, not the exact wording.
3. Grade *Again* if you missed the main idea or had to work it out from scratch. A short pause to think is fine.
4. If the explanation itself is unclear, return to the relevant module before repeating the card.

## Worked example: a short answer with a reason

*"Why use grouped-query attention (GQA)?"*

- **Answer the question:** it makes the key-value (KV) cache smaller.
- **Give the reason:** several query heads share one set of keys and values.
- **Check it with a number:** with 32 query heads and 8 KV heads, the cache is $8/32 = 1/4$ of its size with 32 KV heads.
- **Add one trade-off:** sharing too aggressively can reduce quality.

Spoken: "GQA shares keys and values across groups of query heads. Going from 32 KV heads to 8 makes the cache four times smaller, which leaves room for more requests. Too much sharing can hurt quality."

Then stop. The interviewer can ask for more detail. The saving depends on the head counts, so a different model will give a different ratio.

## When you do not know

Say which part you know and which part you do not: "I know GQA reduces the cache, but I do not remember the quality results." Avoid filling the gap with a guess presented as fact.

The deck practises recall. It does not practise long derivations, coding, or unexpected follow-ups, so use the coding modules and a practice partner for those.
