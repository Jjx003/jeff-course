# Resilience Scenario Modeling

Early on 1 February 1997, a fire destroyed the Aisin Seiki plant in Kariya that made about 99% of Toyota's P-valves, a small brake-system part. Toyota, true to just-in-time, held very little stock of them, and its assembly lines stopped within days. Yet all its lines were running again by 7 February, because 36 Toyota group suppliers, helped by more than 150 subcontractors, improvised production of the valve on equipment never designed for it.

Three years later, on 17 March 2000, lightning started a fire at a Philips chip plant in Albuquerque that burned for about ten minutes. Nokia and Ericsson both bought radio-frequency chips there. Nokia noticed the disruption quickly, had alternative sources and engineers to help, and secured supply. Ericsson had no qualified alternative for some of the chips; it later reported losses widely cited at around \$400 million in revenue (accounts differ on how much of its subsequent handset troubles the fire explains).

Neither event could be predicted. Both could be *prepared for*, and the difference between the outcomes came from preparation made beforehand. This lab gives you a small quantitative model of that preparation: expected loss, the value of mitigations, and the recovery-time comparison that decides whether customers ever notice.

![Resilience scenario portfolio comparing probability, impact, and mitigations](/courses/supply-chain-systems/resilience-portfolio.svg)

## Expected loss

Start with the simplest quantity that lets you compare unlike risks.

> **Definition:** For a disruption scenario with annual probability $p$ and impact $I$ (lost margin, expediting, penalties, scrap, overtime, customer churn), the **expected annual loss** is $E[L] = p \times I$.

The lab has three scenarios:

| Scenario | Annual probability | Impact | Expected annual loss | Recovery time |
|---|---|---|---|---|
| Port closure | 0.18 | \$1,900,000 | \$342,000 | 21 days |
| Supplier quality escape | 0.10 | \$2,700,000 | \$270,000 | 35 days |
| Regional power outage | 0.06 | \$5,500,000 | \$330,000 | 50 days |

Expected loss puts the frequent-but-moderate port closure and the rare-but-severe power outage on a common scale: here they are roughly equal.

## The value of a mitigation

A mitigation reduces a scenario's expected loss by some fraction and costs money every year whether or not the scenario happens.

> **Derivation (net value of a mitigation):** If a mitigation cuts the scenario's expected loss by a fraction $r$, the residual expected loss is $E[L](1 - r)$, so the reduction is $E[L] - E[L](1 - r) = r\,E[L]$. Subtracting the annual cost $C$ gives the net annual value:
>
> $$V = r\,E[L] - C.$$
>
> For the alternate port routing, $V = 0.45 \times 342{,}000 - 120{,}000 = 153{,}900 - 120{,}000 = \text{\textdollar}33{,}900$.

The other two mitigations come out negative on expected value. That does not settle the question, and the solution notes say why. Expected value is the right lens for frequent, moderate risks. For a rare event big enough to threaten the business, the firm should weigh the tail, not just the mean, which is the same reason people insure their houses at a premium above the expected loss.

> **Pitfall:** Ranking mitigations only by expected value. A 6% chance of losing \$5.5 million is not the same risk as a certain loss of \$330,000, even though the expected values match. If a \$5.5 million loss would breach a loan covenant or lose a key customer, protecting against it is worth more than the arithmetic mean suggests.

## Time to recover and time to survive

Probability is the hardest number in the model to estimate, and for rare events it is often a guess. David Simchi-Levi and colleagues proposed a way of working that leans less on it. Their 2014 Harvard Business Review article, based on work with Ford, built the analysis around **time to recover**; later work added **time to survive**.

> **Definition:** **Time to recover** (TTR) is how long a node (a supplier site, a plant, a port) takes to return to full function after a disruption. **Time to survive** (TTS) is how long the network can keep matching supply to demand after that node goes down, using inventory, alternate sources, and alternate routes.

Customers feel a disruption only if TTS runs out before TTR does. The exposed window is

$$
\text{exposure} = \max(0,\ \text{TTR} - \text{TTS}).
$$

![Paired horizontal bars for three scenarios. Port closure: recovery 21 days, survival 28 days, covered with 7 days to spare. Supplier quality escape: recovery 35 days, survival 12 days, a 23-day gap. Regional power outage: recovery 50 days, survival 18 days, a 32-day gap.](/courses/supply-chain-systems/10-ttr-vs-tts.svg)

The figure uses the lab's recovery times as TTR and illustrative survival times. The port closure is covered: 28 days of alternate routing and inventory outlast a 21-day recovery. The quality escape and the power outage both leave gaps, of 23 and 32 days. This view does not need the probabilities at all, which is its strength: it finds the nodes where *any* disruption would hurt customers, so attention goes to them first.

> **Key idea:** A mitigation works in one of two ways: it raises TTS (inventory, qualified alternates, flexible capacity) or it cuts TTR (pre-arranged recovery plans, spare equipment, mutual-aid agreements like the Toyota group's). Toyota's 1997 recovery was a dramatic cut in TTR; Nokia's 2000 response combined a short detection time with alternates that raised TTS.

## What to implement

The starter has three `TODO` functions in `starter/python.py`:

1. `expected_loss(scenario)` — probability times impact.
2. `residual_loss(scenario, mitigation)` — the expected loss multiplied by $(1 - r)$ if the mitigation applies to that scenario, otherwise the unchanged expected loss.
3. `mitigation_value(scenario, mitigation)` — expected loss minus residual loss minus the mitigation's annual cost.

The harness prints each scenario's expected annual loss and each mitigation's net value. Submit when the output matches. Expected output, for checking your arithmetic:

- port closure \$342,000, supplier quality escape \$270,000, regional power outage $330,000
- alternate port routing \$33,900; dual source critical component \$-231,500; backup generation and cold inventory \$-404,500 (printed with the minus sign after the dollar sign, as Python formats it)

## Self-test

1. A scenario has probability 0.05 and impact \$8 million. A mitigation removes 60% of its expected loss for \$200,000 a year. What is the net value? *($E[L] = 400{,}000$; $0.6 \times 400{,}000 - 200{,}000 = \text{\textdollar}40{,}000$.)*
2. A supplier's TTR is 40 days and you hold 25 days of its parts, with no backup. How many days of exposure? Now add a backup that reaches full volume on day 30. *(Without the backup, TTS is 25 days and the exposure is 15 days. With it, the stock covers days 1 to 25 and the backup covers day 30 onward, so the exposure shrinks to the 5 days in between, less if the backup's partial output during its ramp stretches the stock.)*
3. Why can a negative expected-value mitigation still be worth funding? *(It may protect against a tail loss the firm cannot absorb, a strategic customer, or a regulatory requirement.)*
