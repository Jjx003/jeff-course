# The Felt: Free Play

The scenario tables freeze single decisions. This table doesn't: full heads-up hands, street after street, against an opponent who fights back. Heads-up is the purest laboratory for everything in this course — ranges are wide, blinds come every hand, and there's nowhere to hide from marginal decisions.

## The opponents

Three bots, three honest difficulty levels. **Every bot plays with exactly your information**: its own hole cards, the board, the betting so far, and what it has observed about your tendencies. It never sees your cards or the deck — that guarantee is structural (the code that builds a bot's view of the table simply never includes them).

Each bot runs the loop this course taught you — estimate equity by simulation, price the decision, choose a line — and each has a deliberately human leak:

- **Callie (easy)** is a loose-passive calling station. She estimates equity crudely, calls at a steep discount to the correct price, and only raises monsters. *Exploit: value bet relentlessly, never bluff her.*
- **Rocky (medium)** is a by-the-book TAG. Correct pot-odds calls, honest c-bets, semi-bluffed draws — plus a small caution tax that makes him fold slightly too often against serious bets. *Exploit: well-priced aggression.*
- **Vera (hard)** models your range from your actions, tightens it street by street, defends toward MDF, mixes her frequencies — and adapts: fold too much and she bluffs more, call too much and she value bets thinner. *There is no static exploit. Stay balanced.*

## How to learn from it

After every hand, open **"Review the bot's thinking."** You'll see its hole cards and, for each decision, the numbers it ran: the equity it estimated, the range it put you on, the price it computed, and why it picked its line. Compare that against what you were thinking at the same moments — the gap between the two is your study list.

Watch the session read, too: Vera is tracking your fold-to-bet frequency and aggression the same way a good human opponent would. If she starts bluffing you more, that's not bad luck — that's your own fold button leaking information.
