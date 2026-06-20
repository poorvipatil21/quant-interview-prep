# Bayes Theorem

Bayesian reasoning is essential for updating beliefs as new information arrives — critical in signal processing, risk management, and ML.

## Theorem

```
P(H|E) = P(E|H) * P(H) / P(E)
```

Where:
- **P(H)** — prior probability of hypothesis H
- **P(E|H)** — likelihood: probability of evidence given H
- **P(H|E)** — posterior: updated probability after observing E
- **P(E)** — marginal likelihood (normalizing constant)

## Expanding the Denominator

Using the law of total probability:
```
P(E) = P(E|H)*P(H) + P(E|¬H)*P(¬H)
```

## Topics Covered

- Discrete Bayesian updates
- Base rate neglect (a common reasoning failure)
- Naive Bayes classifier
- Sequential updating
- The Monty Hall problem

## Classic Interview Problems

1. A test for a rare disease (1% prevalence) has 99% sensitivity and 95% specificity. You test positive. What is the probability you have the disease?
2. Monty Hall: you pick door 1, host opens door 3 (empty). Should you switch to door 2?
3. You observe 7 heads in 10 flips. What is the posterior distribution on coin bias?

## Running

```bash
python bayes.py
```
