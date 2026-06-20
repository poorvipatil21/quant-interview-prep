# Markov Chains

A Markov chain is a stochastic process where the next state depends only on the current state — the Markov property.

## Definition

A sequence of random variables X_0, X_1, X_2, ... satisfies the Markov property if:
```
P(X_{n+1} = j | X_n = i, X_{n-1}, ..., X_0) = P(X_{n+1} = j | X_n = i)
```

## Transition Matrix

The n×n matrix P where P[i][j] = probability of moving from state i to state j.
- Each row sums to 1 (stochastic matrix)
- P^k gives n-step transition probabilities

## Steady-State Distribution

A distribution π is stationary if:
```
π = π P
```
For an ergodic chain, π is unique and the chain converges to it from any starting state.

## Key Classifications

| Property | Description |
|----------|-------------|
| Irreducible | Every state is reachable from every other state |
| Aperiodic | No fixed cycle length |
| Ergodic | Irreducible + aperiodic → unique steady state |
| Absorbing | Some states have no exit |

## Topics Covered

- Building transition matrices
- Computing steady-state distributions
- Absorbing chains and expected absorption time
- Random walks on graphs
- Application: order book state modeling

## Running

```bash
python markov.py
```
