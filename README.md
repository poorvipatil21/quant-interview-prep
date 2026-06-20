# Quant Interview Prep

A structured repository for quantitative research concepts commonly tested in quant finance interviews at firms like Jane Street, Citadel, Two Sigma, and Jump Trading.

## Topics

| Module | Description |
|--------|-------------|
| [Probability](./probability/) | Combinatorics, conditional probability, distributions |
| [Expected Value](./expected_value/) | EV calculations, variance, risk-neutral pricing |
| [Bayes Theorem](./bayes_theorem/) | Bayesian inference, updating beliefs, applications |
| [Monte Carlo](./monte_carlo/) | Simulation methods, option pricing, convergence |
| [Markov Chains](./markov_chains/) | Transition matrices, steady states, absorbing chains |

## Setup

```bash
pip install -r requirements.txt
```

## Running Examples

Each module is self-contained and can be run directly:

```bash
python probability/basics.py
python expected_value/ev_calculations.py
python bayes_theorem/bayes.py
python monte_carlo/simulations.py
python markov_chains/markov.py
```

## Structure

```
quant-interview-prep/
├── README.md
├── requirements.txt
├── probability/
│   ├── README.md
│   └── basics.py
├── expected_value/
│   ├── README.md
│   └── ev_calculations.py
├── bayes_theorem/
│   ├── README.md
│   └── bayes.py
├── monte_carlo/
│   ├── README.md
│   └── simulations.py
└── markov_chains/
    ├── README.md
    └── markov.py
```

## Interview Tips

- Always state assumptions before solving
- Verify answers with limiting cases or symmetry arguments
- Monte Carlo is a sanity-check tool, not a substitute for closed-form solutions
- Markov chain steady states appear in market microstructure and risk modeling
