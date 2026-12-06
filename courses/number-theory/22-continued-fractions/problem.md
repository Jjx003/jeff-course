# Continued Fractions

How do you find the fraction with a small denominator that comes closest to $\sqrt 2$, or to $\pi$? Decimals will not tell you: $1.4142$ suggests $\frac{7071}{5000}$, while $\frac{99}{70}$ is already within $0.0001$ of $\sqrt 2$ with a denominator seventy times smaller. Continued fractions answer the question systematically.

A finite continued fraction is an expression of the form:

$$
a_0 + \frac{1}{a_1 + \frac{1}{a_2 + \frac{1}{\ddots + \frac{1}{a_n}}}}
$$

Where $a_0$ is an integer, and $a_1, \dots, a_n$ are positive integers. We typically denote this sequence as $[a_0; a_1, a_2, \dots, a_n]$.

Continued fractions offer a powerful way to represent numbers. While decimals depend on an arbitrary base (like 10), continued fractions reveal intrinsic properties of the numbers themselves. Rational numbers always have finite continued fractions, while irrational numbers have infinite ones. 

In this module, you will learn:

- How to compute the continued fraction of a number.
- What convergents are and how to efficiently calculate them.
- The fundamental properties of these convergents and why they represent the "best" rational approximations.
