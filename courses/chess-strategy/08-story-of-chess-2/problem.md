# The Story of Chess II: Science, Cold War & Silicon

Morphy won and couldn't say why — he played principles nobody had written down. The century and a half after him is the story of chess being **explained**: first as laws, then as a profession, then as a state industry, and finally as something machines understand better than we do. Each chapter left tools you're already using.

## Steinitz: the man who wrote the laws (1870s–1894)

**Wilhelm Steinitz**, a Prague-born fighter who began as a swashbuckling Romantic, did something heretical mid-career: he stopped attacking. Studying why attacks *actually* worked, he concluded — scandalously — that **an attack is only justified by an existing advantage**, and that advantages are accumulated in small, listable forms: better development, safer king, better pawn structure, the bishop pair, outposts, open files. Attack without the list and a correct defense refutes you; hold the list's items and the attack eventually plays itself.

If that summary sounds like Part III of this course — yes. Steinitz invented the curriculum. He also became the first **official World Champion** in 1886 (beating Zukertort in a match arranged explicitly for the title), putting a crown on the game that has passed through only seventeen heads since. His ideas were mocked ("the professor"), then vindicated so thoroughly that his heresies are now the boring truisms every coach repeats: *don't attack from an equal position; improve your worst piece; weaknesses must be provoked, fixed, then attacked.*

## Lasker and Capablanca: psychology and clarity (1894–1927)

**Emanuel Lasker** took the title from an aging Steinitz in 1894 and held it **27 years** — still the record. A mathematician and philosopher, Lasker added the human layer: he played the *opponent*, not just the board, choosing objectively second-best moves that were psychologically hardest to face. (He also, usefully for you, wrote that most games below master level are decided by simple oversights — a 130-year-old endorsement of your blunder-check scan.)

**José Raúl Capablanca**, the Cuban who dethroned him in 1921, is the style every positional player still dreams in: effortless clarity, tiny advantages nursed to endgame wins, near-zero blunders (he went **eight years** without losing a single serious game, 1916–1924). Capablanca's advice to students is this course's structure in one line: *study endgames first, because they teach what pieces are actually worth.* When Part II drilled K+Q and K+R before openings got two modules, that was Capa's pedagogy.

**Alexander Alekhine** — the attacking genius who beat Capablanca in 1927 in a marathon match — proved the synthesis: Steinitz's accounting *plus* Romantic fire, deep preparation as a weapon. He also kept the title until death (1946), the only champion to do so, leaving the stage to an entirely new kind of chess power.

## The Soviet machine (1948–1972)

After WWII the USSR turned chess into a **state project**: schools, trainers, stipends, a literature industry — chess as proof of intellectual system. From **Mikhail Botvinnik** (champion from 1948, and, neatly for this story, a computing pioneer who spent his retirement on chess programs) through Smyslov, the magical attacker **Tal**, the granite **Petrosian**, and **Spassky**, every world champion for 24 years was Soviet. The pipeline's teaching method — pattern drilling, endgame-first, annotated classics, adversarial analysis — is, with no exaggeration, the method your course app borrows: spaced repetition of positions IS the Soviet school, automated.

## Fischer: one man against the machine (1972)

**Bobby Fischer**, Brooklyn prodigy (US Champion at 14), matched the entire Soviet system alone: obsessive preparation, universal style, and a competitive fury that produced streaks nobody has equaled — including **20 consecutive wins** against elite opposition en route to the title. The 1972 **Reykjavik** match against Spassky — Cold War theater complete with phone calls from Kissinger, forfeited game two, and demands about cameras — was the most-watched chess event in history to that point. Fischer won, ended 24 years of Soviet reign… and then, echoing Morphy eerily, never defended the title, forfeiting it in 1975 and vanishing into a sad, strange seclusion.

His legacy on your board: the **Fischer clock increment** (the seconds-per-move that make online chess playable) and **Chess960/Fischer Random** (his answer to memorized openings). His legacy on chess itself: the game could make one stubborn individual a world figure. Every chess boom since has been measured against the Fischer boom.

## Kasparov, Deep Blue, and the silicon successors (1985–2017)

**Anatoly Karpov** (champion 1975–1985) perfected python-squeeze positional chess; **Garry Kasparov** — youngest champion ever at 22 after their titanic 1984–85 matches — brought dynamic aggression backed by computer-age preparation, and dominated for two decades.

Then, May 1997: IBM's **Deep Blue** defeated Kasparov in a six-game match, 3½–2½ — the first time a machine beat a reigning champion at classical time controls. The cultural shock was enormous; the technical truth more mundane and more instructive: Deep Blue won with **search and evaluation** — millions of positions per second graded by material, mobility, king safety, structure. You have met this creature: the bots in this course's free play are the same species, miniaturized (piece-square tables and alpha-beta search, right there in `src/lib/chess/bots.ts`). After 1997 the question flipped from "can machines play?" to "how do humans stay interesting?" — and the answer turned out to be: machines made humans *better*, as engines became every player's tireless coach.

**AlphaZero** (DeepMind, 2017) ended a second, subtler myth — that chess knowledge must be programmed. Given only the rules and hours of self-play, its neural network rediscovered — and in places overturned — centuries of theory, crushing the strongest traditional engine in their published match with chess that looked eerily *romantic*: long-term sacrifices, pieces over pawns, initiative über alles. The masters' consensus reaction was delight: the machine had voted, and it voted for **activity** — Steinitz's ledger, Morphy's tempo, your module 4.

## The game right now

**Magnus Carlsen** — champion 2013–2023 and the highest-rated player in history — walked away from the title (that pattern again) while remaining the game's dominant figure. The crown passed through Ding Liren to **Gukesh Dommaraju** of India, who in December 2024 became, at 18, the **youngest world champion ever** — fitting, since India, chess's birthplace, is now its fastest-growing power. Meanwhile the pandemic-era boom (streaming, *The Queen's Gambit*, online blitz) made these the most-played years in chess's fifteen centuries. The game you're learning has never had more players, better free tools, or a healthier argument between styles.

Fifteen centuries, one arc: **every era's heresy became the next era's homework.** Philidor's pawns, Steinitz's laws, the Soviets' drills, the engines' activity-worship — it's all in your modules now. The homework works.

**Next:** the history quiz, then Play the Masters — Morphy's chair is waiting.
