# Primes and the Fundamental Theorem

Every integer bigger than 1 can be broken into smaller factors until the pieces cannot be broken any further. This module names those unbreakable pieces, shows there is an endless supply of them, and proves that the breakdown is always the same no matter how you carry it out. That last fact, unique factorization, is what makes "the exponent of 2 in $n$" or "the primes dividing $n$" well-defined quantities you can compute with.

## Prime Numbers

**Definition (prime, composite):** An integer $p > 1$ is **prime** if its only positive divisors are $1$ and $p$. An integer $n > 1$ that is not prime is **composite**: it can be written $n = a \cdot b$ with $1 < a < n$ and $1 < b < n$. The number $1$ is neither prime nor composite.

The first primes are $2, 3, 5, 7, 11, 13, 17, 19, 23, 29$. They thin out as numbers grow, but irregularly. Write $\pi(x)$ (the Greek letter pi, used here as a function name and unrelated to $3.14159\ldots$) for the number of primes $\le x$. The **Prime Number Theorem**, proved independently by Jacques Hadamard and Charles de la Vallée Poussin in 1896, says $\pi(x)$ behaves like $x / \ln x$ in the sense that the ratio $\pi(x) / (x / \ln x)$ tends to $1$ as $x \to \infty$:

![Left: the prime-counting staircase pi(x) up to 100 against x over ln x. Right: the ratio pi(x) / (x / ln x) for x up to one million, drifting down toward 1](/courses/number-theory/prime-distribution.svg)

You will not prove that theorem here (the final module points toward it), but the picture is worth keeping in mind: primes never run out, and near $x$ roughly one number in $\ln x$ is prime.

Every integer $n > 1$ has at least one prime divisor: its smallest divisor greater than $1$ must be prime, since any factor of it would be an even smaller divisor of $n$. Euclid's proof below leans on exactly this fact.

### Euclid's Proof of Infinite Primes

**Theorem (Euclid, *Elements* IX.20):** There are infinitely many prime numbers.

The strategy is proof by contradiction: assume a finite list contains every prime, then build a number that no prime on the list can divide. Try to find that number yourself first.

> **Proof (infinitely many primes):** Suppose the primes are exactly $p_1, p_2, \ldots, p_k$. Consider
>
> $$
> N = p_1 p_2 \cdots p_k + 1.
> $$
>
> $N > 1$, so $N$ has some prime divisor, which must be one of the $p_i$. That $p_i$ also divides the product $p_1 p_2 \cdots p_k$, so by the linear combination theorem it divides the difference $N - p_1 p_2 \cdots p_k = 1$. No prime divides $1$, a contradiction. So no finite list contains every prime. $\blacksquare$

**Pitfall:** the proof does *not* say $p_1 \cdots p_k + 1$ is prime. For the first six primes, $2 \cdot 3 \cdot 5 \cdot 7 \cdot 11 \cdot 13 + 1 = 30031 = 59 \cdot 509$. The proof only says its prime factors are new.

## Euclid's Lemma

To prove factorization is unique you need to know how primes interact with products: if a prime divides a product, it must divide one of the pieces. This is false for composite numbers ($6 \mid 4 \cdot 9$ but $6 \nmid 4$ and $6 \nmid 9$), so the proof has to use primality, and it does so through Bezout's identity from module 03.

**Theorem (Euclid's Lemma):** If a prime $p$ divides a product $ab$, then $p \mid a$ or $p \mid b$.

Hint for attempting it: if $p \nmid a$, what is $\gcd(a, p)$, and what does Bezout then give you to multiply by $b$?

> **Proof (Euclid's Lemma):** Suppose $p \mid ab$ and $p \nmid a$. The only positive divisors of $p$ are $1$ and $p$, and $p$ does not divide $a$, so $\gcd(a, p) = 1$. By Bezout there are integers $x, y$ with $ax + py = 1$. Multiply by $b$:
>
> $$
> abx + pby = b.
> $$
>
> Both terms on the left are multiples of $p$ (the first because $p \mid ab$), so their sum $b$ is a multiple of $p$. $\blacksquare$

By induction, the lemma extends to longer products: if $p \mid a_1 a_2 \cdots a_m$, then $p$ divides at least one $a_i$.

## The Fundamental Theorem of Arithmetic

**Theorem (Fundamental Theorem of Arithmetic):** Every integer $n > 1$ can be written as a product of primes, and this product is unique apart from the order of the factors.

Collecting equal primes gives the **canonical form** $n = p_1^{e_1} p_2^{e_2} \cdots p_k^{e_k}$ with $p_1 < p_2 < \cdots < p_k$ and every exponent $e_i \ge 1$; for example $360 = 2^3 \cdot 3^2 \cdot 5$. The theorem has two halves, and they need different tools: existence is an induction, uniqueness is Euclid's Lemma.

> **Proof of existence:** Strong induction on $n$. For $n = 2$, $n$ is prime. Assume every $k$ with $2 \le k < n$ is a product of primes. If $n$ is prime we are done. Otherwise $n = ab$ with $1 < a, b < n$; both $a$ and $b$ are products of primes by hypothesis, and multiplying the two products gives one for $n$. $\blacksquare$

> **Proof of uniqueness:** Suppose $n = p_1 p_2 \cdots p_r = q_1 q_2 \cdots q_s$ with all $p_i, q_j$ prime. The prime $p_1$ divides the product $q_1 \cdots q_s$, so by Euclid's Lemma it divides some $q_j$; since $q_j$ is prime, $p_1 = q_j$. Cancel this common factor from both sides and repeat with $p_2$. Each step removes one prime from each side. If one side ran out first we would have $1$ equal to a product of primes, which is impossible, so $r = s$ and the two lists contain the same primes with the same multiplicities. $\blacksquare$

**Key idea:** once factorization is unique, divisibility becomes bookkeeping with exponents. $a \mid b$ exactly when every prime's exponent in $a$ is at most its exponent in $b$; $\gcd$ takes the *smaller* exponent of each prime and $\operatorname{lcm}$ (least common multiple) the *larger*. A number $p_1^{e_1} \cdots p_k^{e_k}$ has $(e_1 + 1)(e_2 + 1)\cdots(e_k + 1)$ positive divisors, because each divisor chooses each exponent independently from $0, 1, \ldots, e_i$.

## Looking Ahead

In the coding module you will put this into practice: the **Sieve of Eratosthenes** to list all primes up to a limit, and trial division to compute the factorization of any integer.
