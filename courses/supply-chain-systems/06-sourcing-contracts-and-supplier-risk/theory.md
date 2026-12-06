# Supplier Choice Is a Portfolio Decision

Single sourcing can reduce unit cost, simplify quality management, and deepen collaboration. It can also create catastrophic exposure if the supplier, region, technology, or logistics lane fails.

Dual sourcing increases optionality, but it is not free. It may reduce scale economies, require duplicate qualification, complicate engineering changes, and weaken learning curves.

## Total cost of ownership

Unit price is only one term. A serious sourcing analysis includes:

- landed cost
- minimum order quantity
- quality losses
- engineering support
- lead-time variability
- inventory required by long lead times
- currency and tariff exposure
- supplier financial health
- recovery time after disruption

## Contracts as coordination devices

Contracts allocate risk and shape behavior. Common mechanisms include:

| Mechanism | Purpose |
|---|---|
| capacity reservation | secures access before demand is final |
| take-or-pay | gives supplier demand certainty |
| volume flexibility band | allows changes within agreed limits |
| revenue sharing | aligns upside for both parties |
| indexed pricing | shares commodity or energy volatility |
| penalty and service clauses | makes reliability economically visible |

## Supplier health

A supplier under financial stress may accept an order and still fail operationally. Supplier health includes balance sheet, labor stability, quality systems, cyber posture, management depth, and dependency on a small number of customers.

## Option value

A backup supplier has option value even if it is not used every week. The option is real only when qualification, tooling, data exchange, and logistics setup are maintained. A supplier listed in a slide but unable to ship usable product is not a meaningful option.

## Valuing a backup supplier

The option can be priced with the same expected-value logic as module 10. Suppose the main supplier suffers an outage in a given year with probability 0.10, an outage lasts 8 weeks, and each week without supply costs \$500,000 of lost margin. With no backup the expected annual loss is $0.10 \times 8 \times 500{,}000 = \text{\textdollar}400{,}000$.

A qualified backup that can ramp to full volume in 2 weeks cuts the exposed window to 2 weeks, so the expected loss falls to $0.10 \times 2 \times 500{,}000 = \text{\textdollar}100{,}000$. The option is worth \$300,000 a year in expected value. If keeping it live (qualification audits, a 15% share of volume at a price premium, periodic test orders) costs \$150,000 a year, it pays.

Three things make the calculation sensitive.

- **Ramp time.** A backup that needs 6 weeks to ramp saves only 2 of the 8 weeks: \$100,000 a year, less than it costs. Ramp time is the term to negotiate and to test.
- **Correlation.** If the backup is likely to be down in the same events, multiply its benefit by the probability it is actually available when needed, which the main article's $p^2 + \rho p(1-p)$ formula provides.
- **Tail loss.** Expected value treats a 1-in-10 chance of losing \$4 million as equivalent to a certain \$400,000 loss. A firm that cannot survive the \$4 million loss should value the option above its expected value.

## Why revenue sharing coordinates

The main article coordinated the chain with a buyback. Revenue sharing does it differently. The supplier charges a low wholesale price $w$ and receives a fraction $1 - \phi$ of each unit's revenue, leaving the retailer a share $\phi$. The retailer's underage cost per lost sale is then $\phi p - w$ and its overage cost per leftover is $w$, so its critical ratio is $(\phi p - w)/(\phi p)$. Setting $w = \phi c$ makes this $(p - c)/p$, the integrated chain's ratio: the retailer faces a scaled copy of the whole chain's economics and orders the chain-optimal quantity, keeping a share $\phi$ of the chain's profit. The price of the arrangement is verification: the supplier must be able to audit the retailer's sales.

## Supplier health

A supplier under financial stress can accept an order and still fail to deliver: it cannot buy materials, retain staff, or fund maintenance. Signals worth tracking include days payable outstanding stretching, requests for early payment or prepayment, concentration of the supplier's revenue in one or two customers, auditor going-concern warnings, quality drift, and management turnover. Several of these are visible to a buyer long before a failure. Some firms deliberately support critical suppliers through downturns (faster payment terms, supply-chain finance, guaranteed minimum volumes) because the cost of replacing them is far larger.
