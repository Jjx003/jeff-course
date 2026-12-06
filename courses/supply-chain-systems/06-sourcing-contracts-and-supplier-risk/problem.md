# Sourcing, Contracts, and Supplier Risk

Choosing a supplier looks like a price negotiation. It is really three design decisions at once: how much of your supply depends on which sources (concentration), who carries the risk of demand turning out high or low (contracts), and what you can do when a source fails (options). This module gives each of those a number. You will see why a second supplier in the same region buys almost nothing, why a perfectly reasonable wholesale-price contract makes the whole chain earn less, and how a buyback clause fixes it.

![Sourcing risk matrix comparing criticality and supplier concentration](/courses/supply-chain-systems/sourcing-risk-matrix.svg)

## Classify before you negotiate

Not every purchase deserves the same attention. The matrix above sorts items by how critical they are to your output and how concentrated their supply is. It descends from Peter Kraljic's 1983 Harvard Business Review portfolio, which split purchases by profit impact and supply risk.

- **Routine** items (low criticality, many suppliers) should be bought cheaply and with little effort: catalogues, auctions, consolidated contracts.
- **Leverage** items (high spend, many suppliers) are where competitive bidding pays.
- **Bottleneck** items (low spend but few sources) can stop the line despite being cheap. Secure supply first, price second.
- **Strategic** items (high criticality, concentrated supply) need long-term relationships, shared planning, and explicit risk plans.

> **Pitfall:** Treating a bottleneck item as routine because its spend is small. A \$2 connector with one qualified source can halt a \$2 million production line. Spend-based procurement reviews systematically miss these.

## Total cost of ownership

Module 01 showed that a lower unit price can be mostly eaten by freight and inventory. **Total cost of ownership** (TCO) extends that landed-cost logic to everything the supplier relationship costs over its life:

- landed cost (price, freight, duties, pipeline and safety-stock holding)
- minimum order quantities and the excess inventory they force
- quality losses: inspection, scrap, rework, warranty claims
- engineering and qualification effort
- currency and tariff exposure
- expected disruption loss, which depends on the supplier's failure probability and your recovery options

The last term is the hardest to estimate and the easiest to ignore. The rest of this module is about estimating it.

## Dual sourcing and correlated failure

Suppose each of two suppliers is unavailable for a meaningful period in any given year with probability $p = 0.10$. If you single-source, you are exposed 10% of years. With two qualified suppliers able to cover each other, you are exposed only when both are down at once. If their failures were independent, that would be $p^2 = 1\%$, a tenfold improvement. They are rarely independent.

> **Derivation (both suppliers down, with correlation):** Model each supplier's annual outage as a 0/1 variable, $X_1$ and $X_2$, each with mean $p$ and variance $p(1-p)$. Their correlation is $\rho = \operatorname{Cov}(X_1, X_2) / (p(1-p))$. Since $\operatorname{Cov}(X_1, X_2) = E[X_1 X_2] - p^2$ and $E[X_1 X_2] = P(\text{both down})$,
>
> $$P(\text{both down}) = p^2 + \rho\,p\,(1-p).$$
>
> It rises linearly from $p^2$ when the outages are independent to $p$ when they are perfectly correlated.

![P(both suppliers down) plotted against the correlation of their outages. With each supplier down 10 percent of years, the joint probability rises linearly from 1 percent at zero correlation, through 5.5 percent at 0.5, to 9.1 percent at 0.9, approaching the single-supplier 10 percent.](/courses/supply-chain-systems/06-correlated-backup.svg)

Two suppliers in the same industrial park share the same power grid, flood plain, labour market, and port. With a correlation of 0.9, the chance both are down is 9.1%: the second supplier has reduced your exposure from 10% to 9.1%, at the cost of a second qualification, split volumes, and duplicated management. Two suppliers that share only a port might have a correlation around 0.5 and a joint outage probability of 5.5%. Only geographic, technological, and sub-supplier diversity buys the near-1% that the independence calculation promised.

> **Key idea:** Diversification is worth what its independence is worth. Before counting a second supplier as a backup, map what the two share: region, port, grid, raw material, sub-supplier, software platform. A shared tier-2 supplier makes two tier-1 suppliers one supplier.

The correlations in the figure are illustrative. In practice they are estimated from history where it exists and from scenario analysis where it does not, and the honest output is a range.

## Contracts allocate risk

A contract decides who loses money when demand is high or low, and that changes what each party orders and builds. The cleanest example is a retailer buying a seasonal product from a manufacturer.

Let the retail price be $p = \text{\textdollar}100$, the manufacturer's production cost $c = \text{\textdollar}30$, and the wholesale price $w = \text{\textdollar}60$. Leftovers are worthless. Demand is normal with mean 1,000 and standard deviation 200. Use the newsvendor logic from module 03.

- **If one firm owned the whole chain**, a lost sale would cost $p - c = \text{\textdollar}70$ and a leftover $c = \text{\textdollar}30$. The critical ratio would be $70/100 = 0.70$, giving an order of $1{,}000 + 0.524 \times 200 \approx 1{,}105$ units and expected chain profit of about \$63,000.
- **The retailer, on its own**, loses $p - w = \text{\textdollar}40$ per lost sale and $w = \text{\textdollar}60$ per leftover. Its critical ratio is $40/100 = 0.40$, so it orders $1{,}000 - 0.253 \times 200 \approx 949$ units. Expected chain profit falls to about \$60,800.

> **Definition:** **Double marginalisation** is the loss that arises when each firm in a chain adds its own margin and optimises separately. The retailer bears all the leftover risk but earns only part of the margin, so it orders less than is best for the chain. About \$2,300 of expected profit is lost here, and both firms could be better off.

A **buyback contract** fixes this by having the manufacturer refund $b$ for each unsold unit. That lowers the retailer's overage cost to $w - b$, so its critical ratio becomes $(p - w)/(p - b)$.

> **Derivation (the coordinating buyback price):** The retailer orders the chain-optimal quantity when its critical ratio equals the chain's:
>
> $$\frac{p - w}{p - b} = \frac{p - c}{p} \quad\Longrightarrow\quad b = p - \frac{p\,(p - w)}{p - c}.$$
>
> Any pair $(w, b)$ satisfying this coordinates the chain, and the choice of $w$ decides how the larger pie is split. With $p = 100$ and $c = 30$, choosing $w = 63$ gives $b = 100 - 100 \times 37/70 \approx 47.14$.

At $w = 63$ and $b \approx 47.14$ the retailer orders 1,105 units. Expected profits are about \$33,300 for the retailer (up from \$32,300) and \$29,700 for the manufacturer (up from \$28,500). Both gain, because the contract recovers the \$2,300 that double marginalisation destroyed. Revenue-sharing contracts, made famous by video-rental chains around 2000, achieve the same coordination differently: a low wholesale price in exchange for a share of each sale.

## Other contract levers

| Mechanism | What it does | Who carries the risk |
|---|---|---|
| Capacity reservation | Buyer pays to hold capacity before demand is known | Buyer pays for the option; supplier is protected from idle capacity |
| Take-or-pay | Buyer commits to pay for a minimum volume | Buyer carries demand risk |
| Quantity flexibility | Buyer may adjust orders within a band (say ±20%) | Shared, bounded |
| Buyback / returns | Supplier refunds unsold units | Supplier carries part of overage risk |
| Revenue sharing | Low wholesale price plus a share of each sale | Shared upside and downside |
| Indexed pricing | Price moves with a commodity or energy index | Shared input-cost volatility |
| Service penalties | Late or short delivery costs the supplier money | Supplier carries reliability risk |

## Options are only real if exercised quickly

A qualified backup supplier is an **option**: you pay a premium (qualification, tooling, a minimum share of volume) for the right to switch volume when the main supplier fails. Its value depends on how much disruption loss it avoids, which depends on how fast it can ramp. A backup that needs 12 weeks to ramp protects you against a 6-month outage but is worthless against a 4-week one. Module 10 turns this into the time-to-recover versus time-to-survive comparison.

> **Pitfall:** Counting a supplier as a backup because it appears on an approved list. If its tooling, quality approval, data connections, and logistics are not current, it cannot ship usable product inside the window that matters, and the option is worth nothing.

## Self-test

1. Each of two suppliers is down 5% of years. What is the chance both are down if independent, and if their outage correlation is 0.6? *(0.25%; $0.0025 + 0.6 \times 0.05 \times 0.95 = 3.1\%$.)*
2. With $p = 80$, $c = 20$, and $w = 50$, what are the chain's and the retailer's critical ratios with no buyback? *(Chain 60/80 = 0.75; retailer 30/80 = 0.375.)*
3. In question 2, what buyback price coordinates the chain? *($b = 80 - 80 \times 30/60 = 40$.)*
4. Why does a shared tier-2 supplier undermine dual sourcing at tier 1? *(The two tier-1 suppliers' outages become highly correlated through it.)*
