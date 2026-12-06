# Primitive Roots

Raise a number to higher and higher powers modulo $n$ and the results eventually cycle back to $1$. This module explains why, and measures the cycles.

It starts with two theorems the rest of the course uses constantly. **Euler's totient function** $\varphi(n)$ counts the residues mod $n$ that have inverses, and **Euler's theorem** says that for any integer $a$ coprime to $n$,
$$
a^{\varphi(n)} \equiv 1 \pmod n,
$$
with **Fermat's little theorem**, $a^{p-1} \equiv 1 \pmod p$ for a prime $p \nmid a$, as the special case $n = p$.

But it does not always take $\varphi(n)$ steps to reach $1$; sometimes a smaller power suffices. The smallest positive $k$ with $a^k \equiv 1 \pmod n$ is called the **order** of $a$ modulo $n$. You will see that the order always divides $\varphi(n)$, and study the elements whose order is as large as possible, exactly $\varphi(n)$. Such elements are called **primitive roots**: their powers run through every invertible residue.

## Learning Objectives

- Define $\varphi(n)$ and prove Euler's theorem and Fermat's little theorem.
- Compute the order of an element and use the fact that it divides $\varphi(n)$.
- State which moduli have primitive roots, and prove that every prime does.

Read the theory section to see how primitive roots work, when they exist, and why.
