# Multi-Street Planning

Expert poker players make their decisions one step ahead. Before acting on the flop, they have already projected what they will do on the turn and river given different run-outs. This is **multi-street planning**: constructing complete hand trees before committing to a line, so that each street's action is consistent with the previous ones and coherent as a whole strategy.

## Why Planning Matters

Without a plan, each street becomes an isolated decision: "Should I bet the turn?" feels like a new question disconnected from the flop action. With a plan, the question becomes: "Does betting the turn fit the line I began on the flop?" This continuity matters because:

- **Sizing consistency**: The geometric growth of bets across streets (established in Module 13) only works if the flop bet anticipates the turn and river bets. At SPR 8, betting a third of the pot on the flop and the turn leaves a river shove of about 2.6 times the pot — the early sizing was too small for the plan to get the stacks in.
- **Range coherence**: If you bet the flop with a wide range (many hands), your turn bet must be narrower — only hands that benefit from continued aggression. A plan determines which hands graduate to the next street.
- **Implied odds calibration**: Speculative hands (draws) are worth calling pre-flop and on the flop only if the future streets will deliver payoff. Planning the turn and river lines determines whether those implied odds are real or imaginary.

## Flop Categories: The Four Hand Buckets

When the flop is dealt, every hand in your range falls into one of four categories:

**1. Bet-Fold** — bet the flop, fold to a raise. These are thin-value hands (second pair with decent kicker, weak top pair on a wet board) or low-equity bluffs. They benefit from immediate fold equity but cannot withstand a raise. Size small (25–40% pot) to keep the risk modest. Plan: if called and the turn does not improve the hand, reassess whether to fire again.

**2. Bet-Call** — bet the flop, call a raise. These are strong enough to commit: sets, two pair, top pair top kicker on many boards, strong flush draws. Size for value (50–75% pot typically). Plan: if called on the flop, continue on most turns that maintain or improve the hand's strength.

**3. Check-Call** — check the flop, call a bet. These are medium-strength hands (top pair with medium kicker, second pair with good kicker) that prefer pot control. They win at showdown often enough but are too vulnerable to over-bluff protection when OOP or too thin to build pots when IP. Plan: if checked through, re-evaluate on the turn.

**4. Check-Raise** — check the flop, raise when bet. Used primarily by the OOP player: strong hands (sets, straights, two pair) combined with strong draws (flush draws, open-ended straight draws). The polarised composition makes the check-raise credible and difficult to exploit. Plan: if called, barrel the turn on most cards that maintain equity or nut advantage.

## Double-Barrel Strategy: Continuing to the Turn

A **double-barrel** is a flop c-bet followed by a turn bet. Not every flop bettor should double-barrel. The decision depends on how the turn card interacts with both ranges:

**Continue with the barrel when:**
- You improved (flopped a flush draw, turned the flush; flopped overcards, turned top pair)
- You retain significant equity (an open-ended straight draw with 8 outs still has approximately 17% river equity — enough to justify aggression)
- The turn card shifts nut advantage toward you (a king or ace on a low board, which your raising range holds far more often than the caller's — and if you hold $K\heartsuit Q\heartsuit$, the $K\spadesuit$ also gives you top pair)
- A blank turn arrived that improves your range more than the caller's range

**Give up the turn when:**
- You were bluffing with total air — no draws, no backdoor equity, no blockers
- The turn card improves the caller's range significantly (a straight or flush completing card when the caller's pre-flop range contains many draws)
- Your range at the turn betting frequency is already full of bluffs relative to value

**Key idea:** A well-calibrated double-barrel frequency stops the caller from profiting by always folding (your bluffs would print) or always calling (your bluffs would burn). The calibration comes from Module 11: at a bet of $B$ into a pot of $P$, the bluff-to-value ratio should not exceed $\alpha = B/(P+B)$ — equivalently, bluffs should be at most $B/(P+2B)$ of the betting range.

## Triple-Barrel Bluffs: High Risk, Specific Conditions

A **triple-barrel bluff** bets all three streets as a bluff. This is the highest-commitment line in poker: the opponent has called twice already, so their range is weighted toward strong hands. Conditions for a credible triple-barrel:

- **Equity throughout**: The best triple-barrel candidates had real equity on the earlier streets. A missed flush draw on the river has 0% equity, but its 9 outs on the flop and turn paid for the first two barrels, and on the river it has no showdown value — so betting is the only way it wins. Total air never had that equity to pay for the journey.
- **Backdoor draws**: A hand like $9\heartsuit 8\heartsuit$ on $A\heartsuit 5\clubsuit 2\diamondsuit$ has backdoor straight and flush possibilities. If the turn brings $7\heartsuit$, a genuine draw develops (a flush draw plus a gutshot to the 6); if the river brings another heart, the hand makes a flush. These backdoor sequences justify bluffing through multiple streets because the hand has legitimate equity trajectories.
- **Board story coherence**: The triple-barrel is most credible when the board run-out is consistent with the aggressor's range. Three streets of betting on $A\clubsuit K\spadesuit 2\heartsuit$ / $J\heartsuit$ / $3\diamondsuit$ tells a believable story for $AK$, $KK$, $AA$ — hands in the aggressor's range. Three streets on a board that heavily favours the caller's range tells no coherent story.

Total-air bluffs (no equity, no draws, no backdoors) should not triple-barrel. They cannot represent a credible range and the EV is negative against any reasonable calling frequency.

## Delayed C-Bets: The Float

A **float** (or delayed c-bet) is checking the flop and then betting the turn after the opponent checks the turn back. Two primary uses:

1. **IP on wet boards**: When IP and the flop is dynamic, checking the flop controls pot size and avoids betting into a caller's range that connects better. When a blank turn arrives, betting attacks the opponent's checking range — now revealed as weak by their check-back.
2. **OOP to balance the checking range**: By checking the flop with some strong hands (as discussed in Modules 15 and 16), the OOP player builds a checking range containing both medium and strong hands. Betting the turn with those strong hands then applies credible pressure.

A float must have a plan attached: if you check the flop with the intention of betting the turn, execute the bet on the relevant turns. Checking the flop and then checking the turn is a passive line that rarely leads to value extraction.

## River Play: The Convergence Point

By the river, ranges have been compressed. Every card is known, every action has filtered which hands remain. The river is the **convergence point** where bluffs and value hands must be separated cleanly:

- **Every bet needs a clear reason**: On the river there is no more equity to realize, so a bet is either value (worse hands call) or a bluff (better hands fold). Equilibrium strategies still mix — the marginal bluffs and bluff-catchers are indifferent by construction — but a medium hand that bets "to see where it stands" is neither, and is the classic river leak.
- **River sizing is critical**: Unlike earlier streets, there is no later street to correct a mis-sized bet. The river bet size must be calibrated precisely — sizing up to extract maximum value or to maximise fold equity, depending on whether the hand is a value bet or a bluff.
- **Blocking considerations**: The best river bluff candidates are hands that block the nut holdings the opponent might call with. Bluffing with a hand that contains the $A\spadesuit$ on a flush-completing board removes some of the opponent's nut flush combinations, making their calling range slightly thinner.

## Implied Odds Across Streets

**Implied odds** are the future bets expected when completing a speculative hand. They justify calling on earlier streets with less-than-direct-odds equity:

$$\text{EV}(\text{call with draw}) = P(\text{hit}) \times (P_{\text{pot}} + I) - \text{call cost}$$

where $P_{\text{pot}}$ is the pot after your call (the old pot, villain's bet and your call) and $I$ is the expected additional amount won when hitting (the implied winnings). The draw is worth calling when the full expression is positive — which requires that implied odds $I$ are real and collectible. Setting the EV to zero gives the $I$ you need, and it grows fast as your outs shrink:

![Bar chart of the extra winnings needed to break even when calling a pot-sized 100-dollar turn bet into a 100-dollar pot, by number of outs with one card to come. A 4-out gutshot needs 850 dollars more, an 8-out open-ender 275, a 9-out flush draw 211, 12 outs 83 and 15 outs 7; at 16 outs the direct price is already good.](/courses/poker-theory/implied-odds-needed.svg)

**Pitfall:** Implied odds are not a licence to call with any draw. A gutshot facing a pot-sized turn bet needs to win more than eight times the original pot on the river to break even — more than most opponents have behind, and far more than they'll pay when the straight card is obvious.

**Planning connects to implied odds**: the quality of implied odds depends on whether you have a clear betting plan for when you hit. An unclear plan on completing the draw means implied odds are overestimated. A specific plan ("bet 80% pot on the river when the flush completes; opponent calls with top two pair") makes implied odds real.

## The Multi-Street Decision Tree

```mermaid
flowchart TD
    Flop["Flop Decision"] --> BF["Bet-Fold (thin value)"]
    Flop --> BC["Bet-Call (strong hand)"]
    Flop --> CC["Check-Call (medium hand)"]
    Flop --> CR["Check-Raise (nuts + draws OOP)"]
    BF --> TurnGup["Turn: check or give up if missed"]
    BC --> TurnBarrel["Turn: barrel if improved or have equity"]
    CC --> TurnReval["Turn: re-evaluate vs run-out"]
    CR --> TurnPress["Turn: continue if called"]
    TurnBarrel --> RiverPolar["River: polarised pure bet or check"]
    TurnGup --> RiverFold["River: bluffcatcher or fold"]
    TurnReval --> RiverAdapt["River: adapt to run-out and pot size"]
```

## Recap

- **Plan all three streets before acting on the flop.** Sizing, range, and implied odds all depend on a coherent multi-street line.
- **Bet-fold** hands bet small and give up to raises; **bet-call** hands bet for value and stack off; **check-call** hands pot-control; **check-raise** hands polarise aggressively.
- **Double-barrel** when you improved, have equity, or have nut advantage on the turn card. Give up when bluffing with no equity and the turn improves the caller's range.
- **Triple-barrel** only when you have sustained equity or a coherent board story; avoid with total air and no draws.
- **Implied odds** justify speculative calls when the plan for extracting payment on later streets is specific and realistic.

**Next:** [Module 18 — ICM and Tournament Theory](../18-icm-and-tournament-theory/) — a parallel branch of the course exploring how chip values change in tournament settings, and how that alters every decision we've been analysing. After Module 18 and its quiz (Module 19), [Module 20 — Putting It All Together](../20-putting-it-together/) closes the course by synthesising every concept into a practical study and improvement framework.
