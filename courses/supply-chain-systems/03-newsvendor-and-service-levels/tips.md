# Tips

- Write down $C_u$ and $C_o$ before choosing any service level. If nobody can estimate them, that is the real problem to solve.
- Use the critical ratio for one-shot decisions (seasonal buys, perishables, capacity booked once) and the reorder-point and safety-stock logic for repeated replenishment. The second is the first applied to each lead time.
- A critical ratio below 0.5 means ordering below the median. That is correct for low-margin goods with expensive leftovers, not a mistake.
- Ask which service metric is meant. "95%" as a cycle service level and "95%" as a fill rate are very different stock levels; convert with $L(z) = (1-\beta)Q/\sigma_{LTD}$.
- Remember the convexity: each extra nine of service costs more safety stock than the previous one.
- Include lead-time variance: $\sigma_{LTD} = \sqrt{\bar L\sigma_d^2 + d^2\sigma_L^2}$. For fast movers the $d^2\sigma_L^2$ term usually dominates, so check it first.
- Use the same time unit everywhere. Daily demand with a lead time in weeks is the most common arithmetic error in safety-stock spreadsheets.
- Obsolescence, perishability, or fashion risk raises $C_o$; a hard-to-substitute, high-margin item raises $C_u$.
