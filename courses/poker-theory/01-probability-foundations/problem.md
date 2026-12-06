# Probability Foundations

Good poker decisions are not guesses — they are probability estimates dressed up in real time. Before we can talk about pot odds, equity, or expected value, we need a firm grip on the mathematics of a 52-card deck. This module builds that foundation from the ground up.

## How this course trains you

Each section of the course runs the same loop, because knowing a formula and *using it with chips in front of you* are different skills:

1. **Read** the theory and its derivations — you'll always see *why* a number is what it is.
2. **Quiz** yourself right after, while it's fresh.
3. **Drill and review** — the [Numbers deck](/tracks/poker-theory/problems/poker-numbers-deck) and speed drills use spaced repetition to turn lookups into reflexes.
4. **Sit at the practice table.** The *"The Felt"* modules deal you real decision points on a live table: a guided mode that walks the reasoning with you, a practice mode that deals spots cold and brings back the ones you fumble, and an AI coach that grades your written reasoning against the ideal line.

If you only read and quiz, you'll know poker math. If you close each section at the felt, you'll *play* it.

---

## The 52-Card Deck

A standard deck has 52 cards: 13 ranks (2 through Ace) across 4 suits (clubs ♣, diamonds ♦, hearts ♥, spades ♠). Every hand of hold'em starts by drawing 2 hole cards from those 52.

---

## Combinatorics: Counting Without Listing

Listing every two-card hand by hand would take 1,326 lines, so you need a way to count a set without writing it out.

**Definition:** The **binomial coefficient** $\binom{n}{k}$ ("$n$ choose $k$") is the number of ways to choose $k$ items from $n$ when order doesn't matter. Here $n!$ ("$n$ factorial") means $n \times (n-1) \times \cdots \times 1$:

$$\binom{n}{k} = \frac{n!}{k!\,(n-k)!}$$

For our hole cards, $n = 52$ and $k = 2$:

$$\binom{52}{2} = \frac{52 \times 51}{2} = 1{,}326 \text{ total starting-hand combos}$$

Every probability calculation in hold'em ultimately divides some subset of combos by 1,326 (or by whatever remains after accounting for known cards).

---

## Hand Combo Counting

Once you know $\binom{n}{k}$, counting how many ways to make each hand type is straightforward.

### Pocket Pairs

A specific pair (e.g., pocket Aces) requires 2 cards of the same rank. There are 4 suits available, so:

$$\binom{4}{2} = 6 \text{ combinations per pair}$$

For example, AA has exactly 6 combos: A♠A♥, A♠A♦, A♠A♣, A♥A♦, A♥A♣, A♦A♣.

### Suited Hands

A specific suited hand (e.g., AKs) requires both cards to share a suit. There are 4 suits, so:

$$4 \text{ combinations per suited hand}$$

AKs: A♠K♠, A♥K♥, A♦K♦, A♣K♣.

### Offsuit Hands

A specific offsuit hand (e.g., AKo) requires the two cards to have **different** suits. The first card has 4 suit choices, the second has 3 remaining:

$$4 \times 3 = 12 \text{ combinations per offsuit hand}$$

```mermaid
graph TD
    Deck["52-card deck\n1326 total combos"]
    Deck --> Pair["Pocket pair\n(same rank)\n6 combos"]
    Deck --> Suited["Suited hand\n(same suit)\n4 combos"]
    Deck --> Offsuit["Offsuit hand\n(different suits)\n12 combos"]
    Pair --> PairEx["e.g. AA:\nA♠A♥ A♠A♦ A♠A♣\nA♥A♦ A♥A♣ A♦A♣"]
    Suited --> SuitEx["e.g. AKs:\nA♠K♠ A♥K♥\nA♦K♦ A♣K♣"]
    Offsuit --> OffEx["e.g. AKo:\n12 suit permutations"]
```

### Worked Example: AK

AK total = AKs + AKo = 4 + 12 = **16 combinations**.

This is why AK blocks aces: holding A♥K♥ removes two specific cards from the deck, collapsing the remaining AA combos from 6 to just 3.

---

## Outs: Counting Your Winners

**Definition:** An **out** is any unseen card that will improve your hand to (likely) the best hand. "Unseen" means not in your hand and not on the board — you can't see your opponent's cards, so you treat them as still in the deck. Counting outs is the first step toward estimating your equity.

| Draw Type | Outs | Reasoning |
|---|---|---|
| Flush draw | 9 | 13 cards per suit − 4 already seen = 9 remaining |
| Open-ended straight draw (OESD) | 8 | 4 cards of each of 2 ranks complete the straight |
| Gut-shot (inside) straight draw | 4 | Only one rank fills the gap |
| Overcards (two) | 6 | 3 remaining of each overcard rank |
| Pair → two pair or trips | 5 | 3 cards pair your kicker + 2 cards pair your top card |

**Pitfall:** These counts assume clean outs. An out is *tainted* when the same card can give your opponent a better hand — the heart that completes your six-high flush also completes anyone's ace-high flush; the card that pairs the board can fill a full house. Count those at a discount, and never count one card twice when it appears in two of your draws (the T♦ that completes both your flush and your straight is one out, not two).

---

## The Rule of 2 and 4

Once you have an out count, you need your approximate **equity** — the percentage of the time you'll win at showdown. The exact calculation requires counting all remaining deck combinations, but a fast mental shortcut works remarkably well:

> **Rule of 4:** with two cards to come (flop → turn → river), multiply your outs by 4 to get your approximate equity percentage.
>
> **Rule of 2:** with one card to come (turn → river), multiply your outs by 2.

$$\text{Equity} \approx \text{outs} \times 4\% \quad (\text{two cards to come})$$

$$\text{Equity} \approx \text{outs} \times 2\% \quad (\text{one card to come})$$

### Worked Example: Flush Draw on the Flop

You hold A♥K♥. The flop comes Q♥7♥2♣. You have 9 flush outs.

- **Two cards to come:** $9 \times 4 = 36\%$ equity (exact: ~35%)
- **One card to come (just the turn):** $9 \times 2 = 18\%$ equity (exact: $9/47 \approx 19.1\%$; from the turn to the river it is $9/46 \approx 19.6\%$)

The rule is an approximation. The figure compares it with the exact count for every out total from 1 to 20:

![Two panels comparing the Rule of 4 and Rule of 2 with exact hit probabilities for 1 to 20 outs. With two cards to come the dashed Rule-of-4 line tracks the exact curve up to about 9 outs and then runs above it, reaching 60% against an exact 54.1% at 15 outs; with one card to come the Rule-of-2 line sits slightly below the exact n/46 line.](/courses/poker-theory/equity-vs-outs.svg)

The Rule of 4 is almost perfect for 4–9 outs and overestimates for big draws; the Rule of 2 slightly underestimates everywhere. If you want to know where the 4 comes from, and how to correct it for big draws, open the derivation.

> **Derivation (why outs × 4 works, and when it breaks):** With $n$ outs and 47 unseen cards on the flop, you miss the turn with probability $(47-n)/47$ and then miss the river with probability $(46-n)/46$. You hit at least once with probability
>
> $$P(\text{hit}) = 1 - \frac{(47-n)(46-n)}{47 \cdot 46} = \frac{93n - n^2}{2162}.$$
>
> The first term, $93n/2162 \approx 4.3n\%$, is where "times 4" comes from. The second, $-n^2/2162 \approx -0.046n^2\%$, is the overlap you'd double-count if you simply added the turn and river chances. For 9 outs it is $38.7\% - 3.7\% = 35.0\%$, so the two errors in "×4" nearly cancel. For 15 outs the overlap is $10.4\%$ and outs × 4 = 60% overshoots the true 54.1%. A common fix above 8 outs is $4n - (n - 8)$: for 15 outs, $60 - 7 = 53\%$. With one card to come the exact answer is $n/46 \approx 2.17n\%$, so the Rule of 2 always runs slightly low. The full treatment is in `theory.md`.

---

## Combo Removal and Blockers

When you hold specific cards, you **block** combos that your opponent might have. This is a powerful advanced concept that builds directly on combo counting.

**Example:** You hold A♠ on a board of K♥7♦2♣. How many AA combos can your opponent hold?

With A♠ in your hand, only 3 Aces remain (A♥, A♦, A♣). The remaining AA combos:

$$\binom{3}{2} = 3 \text{ combos of AA remaining}$$

Down from 6 to 3 — you've cut the probability of running into Aces exactly in half. This "blocker effect" underpins advanced range construction and is explored further in Module 07 (Range Theory).

**Key idea:** Every count in this course is "combos still possible given the cards you can see." Your own hand and the board are information: each card you hold deletes every opponent combo that needed it.

---

## Putting Numbers on Starting Hands

With combo counting in hand, we can compute the probability of being dealt any hand type:

| Hand | Combos | Probability (out of 1,326) |
|---|---|---|
| Any specific pair (e.g. AA) | 6 | 0.45% |
| Any pair (13 ranks × 6) | 78 | 5.88% |
| Any specific suited hand | 4 | 0.30% |
| Any specific offsuit hand | 12 | 0.90% |
| AK (suited + offsuit) | 16 | 1.21% |

These numbers explain why pocket Aces only come around once every ~221 hands ($1/0.00452$), and why you'll see AK roughly once every 83 hands.

---

## Recap

- The deck yields **1,326** total two-card starting combos: $\binom{52}{2}$.
- Pocket pairs have **6** combos; suited hands **4**; offsuit hands **12**.
- **Outs** are unseen cards that complete your drawing hand. Common counts: flush draw = 9, OESD = 8, gut-shot = 4, two overcards = 6.
- The **Rule of 4** (two cards to come) and **Rule of 2** (one card to come) convert out counts to approximate equity percentages instantly.
- Holding a card **blocks** your opponent's combos — a critical concept for range analysis.

Next up: [Module 02 — Combinatorics Quiz](../02-combinatorics-quiz/) where you'll drill these calculations with fresh randomised numbers.
