# Expected Value

Expected value (EV) is the foundation of rational decision-making under uncertainty.

## Definition

For a discrete random variable X:
```
E[X] = Σ x_i * P(X = x_i)
```

For a continuous random variable:
```
E[X] = ∫ x * f(x) dx
```

## Key Properties

- **Linearity**: E[aX + bY] = aE[X] + bE[Y]  (holds regardless of independence)
- **Law of total expectation**: E[X] = E[E[X|Y]]
- **Variance**: Var[X] = E[X²] - (E[X])²

## Topics Covered

- Basic EV calculations
- Kelly criterion for bet sizing
- St. Petersburg paradox and utility theory
- Risk-neutral pricing intuition
- Martingales

## Classic Interview Problems

1. You roll a die and can roll again once to maximize your score. What is the optimal strategy and EV?
2. A game pays $2^n where n is the number of heads before the first tail. How much would you pay to play?
3. What bet size maximizes long-run wealth growth? (Kelly criterion)

## Running

```bash
python ev_calculations.py
```
