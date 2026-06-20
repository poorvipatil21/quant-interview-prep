# Probability

Core probability concepts for quant interviews.

## Topics Covered

### Combinatorics
- Permutations and combinations
- Binomial coefficients
- Inclusion-exclusion principle

### Conditional Probability
- Definition: P(A|B) = P(A ∩ B) / P(B)
- Law of total probability
- Independence vs. mutual exclusivity

### Common Distributions
- Binomial, Poisson, Geometric
- Uniform, Normal, Exponential

## Key Formulas

**Birthday Problem** — probability that at least two people in a group of n share a birthday:
```
P(collision) = 1 - (365/365)(364/365)...(365-n+1)/365
```
With n=23, P ≈ 0.507.

**Geometric Distribution** — number of trials until first success with probability p:
```
E[X] = 1/p,   Var[X] = (1-p)/p^2
```

## Classic Interview Problems

1. You flip a fair coin until you get two heads in a row. What is the expected number of flips?
2. What is the probability that a random permutation of n elements is a derangement?
3. You draw cards without replacement. What is the probability of drawing an ace before a king?

## Running

```bash
python basics.py
```
