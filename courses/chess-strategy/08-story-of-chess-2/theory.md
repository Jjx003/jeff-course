# Story II — The Champions' Table & Deeper Cuts

## The complete line of world champions

| # | Champion | Reign | One-line legacy |
|---|---|---|---|
| 1 | Wilhelm Steinitz | 1886–1894 | Wrote the positional laws |
| 2 | Emanuel Lasker | 1894–1921 | Psychology; the 27-year record |
| 3 | José Raúl Capablanca | 1921–1927 | Clarity; endgames-first pedagogy |
| 4 | Alexander Alekhine | 1927–1935, 1937–1946 | Preparation as a weapon; died with the crown |
| 5 | Max Euwe | 1935–1937 | The amateur interregnum (and later FIDE president) |
| 6 | Mikhail Botvinnik | 1948–57, 58–60, 61–63 | The Soviet school's architect |
| 7 | Vasily Smyslov | 1957–1958 | Harmony (and an opera-quality baritone — Philidor would approve) |
| 8 | Mikhail Tal | 1960–1961 | Sacrificial sorcery; chess's most-loved attacker |
| 9 | Tigran Petrosian | 1963–1969 | Prophylaxis made armor |
| 10 | Boris Spassky | 1969–1972 | The universal style |
| 11 | Bobby Fischer | 1972–1975 | One man vs the machine; the first boom |
| 12 | Anatoly Karpov | 1975–1985 | The python squeeze |
| 13 | Garry Kasparov | 1985–2000 | Dynamism + computers; the Deep Blue chapter |
| 14 | Vladimir Kramnik | 2000–2007 | The Berlin Wall defense; beat Kasparov |
| 15 | Viswanathan Anand | 2007–2013 | India's first — the current boom's seed |
| 16 | Magnus Carlsen | 2013–2023 | Highest rating ever; walked away |
| 17 | Ding Liren | 2023–2024 | China's first |
| 18 | Gukesh Dommaraju | 2024– | Youngest ever, at 18 |

(The 1993–2006 period had a rival "classical" title line after Kasparov split from FIDE — Kramnik's 2000 win and the 2006 reunification match resolved it. Chess politics is a game with worse rules.)

## Steinitz's accumulation theory, as a usable list

The "elements" Steinitz taught players to count, essentially unchanged since the 1880s — and deliberately familiar from your modules:

1. Development lead (temporary — spend it or lose it)
2. King safety differential
3. Pawn-structure health (islands, weaklings, passers)
4. The bishop pair / good-vs-bad minor pieces
5. Outposts and weak squares
6. Open files and the 7th rank
7. Space and the center
8. Material (last on purpose — the others explain when it lies)

His two operating rules: **with the advantage you must attack** (or it evaporates), and **the defender must defend exactly** — equal positions punish aggression. Modern engines' evaluations are, structurally, this list with tuned weights.

## Deep Blue vs AlphaZero: the two machine philosophies

Worth keeping crisp, since both live in your app:

- **Deep Blue (1997)**: hand-written evaluation (material, mobility, king safety…) + brute-force search — ~200 million positions/second. Human knowledge, machine speed. Your free-play bots are this design in miniature: the piece-square tables you can read in `src/lib/chess/bots.ts` are a tiny hand-written evaluation, and Vera's alpha-beta search is Deep Blue's algorithm at hobby scale.
- **AlphaZero (2017)**: a neural network that learned evaluation AND move-selection from pure self-play, searching thousands (not millions) of positions but judging them with learned intuition. Machine knowledge, machine speed. Its style — material sacrificed for initiative, pieces over pawns — read as a vindication of the Romantic-through-Morphy instinct, now with proof.
- The synthesis won: modern engines (Stockfish with NNUE networks, Leela) combine learned evaluation with deep search, and human professionals train WITH them the way pianists use recordings — which settled the 1997-era dread: engines didn't kill chess; they turned out to be the best chess teachers ever built.

## The booms, quantified-ish

Three participation explosions: **1972** (Fischer — US club membership multiplied within a year), **1997** (Deep Blue — chess as an AI story), and **2020–present** (pandemic + streaming + *The Queen's Gambit* — online sites reported user growth in the tens of millions; the show alone drove measurable spikes in set sales and site signups). The third is the one you're in: more rated games are played per day now than in any year of Fischer's era. Your practice pool is the largest in history — statistically, so is your improvement ceiling.
