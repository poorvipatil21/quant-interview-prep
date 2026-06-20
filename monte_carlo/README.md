# Monte Carlo Simulations

Monte Carlo methods use repeated random sampling to estimate numerical quantities. Indispensable for pricing exotic derivatives and stress-testing portfolios.

## Core Idea

To estimate E[f(X)]:
1. Sample x_1, x_2, ..., x_n from the distribution of X
2. Compute the sample mean: (1/n) Σ f(x_i)
3. By the Law of Large Numbers, this converges to E[f(X)]

## Convergence Rate

Standard error of the estimate scales as:
```
SE = σ / √n
```
To halve the error you need 4× as many samples. This rate is independent of dimension — the key advantage over numerical integration in high dimensions.

## Variance Reduction Techniques

| Technique | Description |
|-----------|-------------|
| Antithetic variates | Pair each sample u with 1-u |
| Control variates | Leverage a correlated quantity with known expectation |
| Importance sampling | Sample from a distribution that focuses on the "important" region |
| Stratified sampling | Partition the sample space and sample each stratum equally |

## Topics Covered

- Estimating π via geometric sampling
- Option pricing (European, Asian)
- Value at Risk (VaR) estimation
- Convergence analysis and error bounds

## Running

```bash
python simulations.py
```
