### Recap

- **Pell's equation** $x^2 - Dy^2 = 1$ has infinitely many solutions for any non-square $D > 0$.
- All solutions can be found among the **convergents** of the continued fraction of $\sqrt{D}$.
- The **fundamental solution** $(x_1, y_1)$ occurs just before the end of the first period (if the period length $m$ is even) or the second period (if $m$ is odd).
- Every other solution can be generated using powers of $(x_1 + y_1\sqrt{D})$.

### Historical Note

The name is a mistake: Euler attributed to John Pell a solution method that was actually William Brouncker's, and the label stuck. Indian mathematicians had studied the equation for centuries before. Brahmagupta (628 CE) found the composition rule *bhāvanā*, which builds new solutions from known ones, much like multiplying $x + y\sqrt D$ above. The cyclic *chakravala* method, which finds a solution from scratch, was described by Jayadeva and refined by Bhāskara II (1150), who gave $x = 1766319049$, $y = 226153980$ for $D = 61$ as a worked example, five centuries before Fermat posed the same case as a challenge to European mathematicians in 1657. Lagrange gave the first complete proof that a solution exists for every non-square $D$.

[Next up, let's write an algorithm to find these fundamental solutions!](/tracks/number-theory/problems/pells-equation-solver)