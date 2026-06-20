"""
Probability — core concepts and classic interview problems.
"""

import math
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Combinatorics helpers
# ---------------------------------------------------------------------------

def combinations(n: int, k: int) -> int:
    return math.comb(n, k)


def permutations(n: int, k: int) -> int:
    return math.perm(n, k)


def derangement_count(n: int) -> int:
    """Number of permutations of n elements with no fixed point."""
    return round(math.factorial(n) / math.e)


def derangement_probability(n: int) -> float:
    """P(random permutation of n is a derangement) → 1/e as n → ∞."""
    return derangement_count(n) / math.factorial(n)


# ---------------------------------------------------------------------------
# Birthday problem
# ---------------------------------------------------------------------------

def birthday_collision_probability(n_people: int, n_days: int = 365) -> float:
    """P(at least two people share a birthday) in a group of n_people."""
    if n_people > n_days:
        return 1.0
    p_no_collision = 1.0
    for i in range(n_people):
        p_no_collision *= (n_days - i) / n_days
    return 1 - p_no_collision


def birthday_group_size_for_probability(target_prob: float, n_days: int = 365) -> int:
    """Smallest group size such that P(collision) >= target_prob."""
    n = 1
    while birthday_collision_probability(n, n_days) < target_prob:
        n += 1
    return n


# ---------------------------------------------------------------------------
# Conditional probability
# ---------------------------------------------------------------------------

def conditional_probability(p_a_and_b: float, p_b: float) -> float:
    """P(A|B) = P(A ∩ B) / P(B)."""
    if p_b == 0:
        raise ValueError("P(B) must be > 0")
    return p_a_and_b / p_b


def law_of_total_probability(likelihoods: list[float], priors: list[float]) -> float:
    """
    P(E) = Σ P(E|H_i) * P(H_i)

    Args:
        likelihoods: P(E|H_i) for each hypothesis
        priors:      P(H_i) for each hypothesis (must sum to 1)
    """
    if abs(sum(priors) - 1.0) > 1e-9:
        raise ValueError("Priors must sum to 1")
    return sum(l * p for l, p in zip(likelihoods, priors))


# ---------------------------------------------------------------------------
# Classic interview problems
# ---------------------------------------------------------------------------

def expected_flips_two_heads_in_row() -> float:
    """
    Expected number of fair coin flips until HH appears.

    State transitions:
      S0 (start)  --H--> S1, --T--> S0
      S1 (one H)  --H--> done, --T--> S0

    Let E0 = E[flips from S0], E1 = E[flips from S1].
      E0 = 1 + 0.5*E1 + 0.5*E0
      E1 = 1 + 0.5*0  + 0.5*E0
    Solving: E0 = 6.
    """
    # Verify algebraically
    # E0 = 1 + 0.5*E1 + 0.5*E0  =>  0.5*E0 = 1 + 0.5*E1
    # E1 = 1 + 0.5*E0
    # 0.5*E0 = 1 + 0.5*(1 + 0.5*E0) = 1.5 + 0.25*E0
    # 0.25*E0 = 1.5  =>  E0 = 6
    return 6.0


def simulate_flips_two_heads_in_row(n_trials: int = 100_000, rng_seed: int = 42) -> float:
    """Monte Carlo verification of expected_flips_two_heads_in_row."""
    rng = np.random.default_rng(rng_seed)
    total_flips = 0
    for _ in range(n_trials):
        prev, count = 0, 0
        while True:
            flip = rng.integers(0, 2)
            count += 1
            if flip == 1 and prev == 1:
                break
            prev = flip
        total_flips += count
    return total_flips / n_trials


def ace_before_king_probability() -> float:
    """
    P(draw an ace before a king) from a standard shuffled deck.

    Only the relative order of aces and kings matters.
    There are 8 such cards; P(first of the 8 is an ace) = 4/8 = 0.5.
    """
    return 4 / 8


def simulate_ace_before_king(n_trials: int = 200_000, rng_seed: int = 0) -> float:
    """Monte Carlo verification of ace_before_king_probability."""
    rng = np.random.default_rng(rng_seed)
    deck = np.array([1] * 4 + [2] * 4 + [0] * 44)  # 1=ace, 2=king, 0=other
    successes = 0
    for _ in range(n_trials):
        rng.shuffle(deck)
        for card in deck:
            if card == 1:
                successes += 1
                break
            if card == 2:
                break
    return successes / n_trials


# ---------------------------------------------------------------------------
# Distributions summary
# ---------------------------------------------------------------------------

def distribution_summary():
    """Print key stats for common discrete and continuous distributions."""
    print("=== Common Distributions ===\n")

    print("Binomial(n=10, p=0.3)")
    dist = stats.binom(n=10, p=0.3)
    print(f"  E[X] = {dist.mean():.4f},  Var[X] = {dist.var():.4f}\n")

    print("Poisson(lambda=5)")
    dist = stats.poisson(mu=5)
    print(f"  E[X] = {dist.mean():.4f},  Var[X] = {dist.var():.4f}\n")

    print("Geometric(p=0.2)  - number of trials until first success")
    dist = stats.geom(p=0.2)
    print(f"  E[X] = {dist.mean():.4f},  Var[X] = {dist.var():.4f}\n")

    print("Normal(mu=0, sigma=1)")
    dist = stats.norm(loc=0, scale=1)
    print(f"  E[X] = {dist.mean():.4f},  Var[X] = {dist.var():.4f}\n")

    print("Exponential(rate=2)  - E[X]=1/rate")
    dist = stats.expon(scale=0.5)
    print(f"  E[X] = {dist.mean():.4f},  Var[X] = {dist.var():.4f}\n")


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("PROBABILITY - BASICS")
    print("=" * 55)

    print("\n--- Combinatorics ---")
    print(f"C(10, 3) = {combinations(10, 3)}")
    print(f"P(10, 3) = {permutations(10, 3)}")
    print(f"Derangements of 5 elements: {derangement_count(5)}")
    print(f"P(derangement, n=10):        {derangement_probability(10):.6f}  (1/e ~= {1/math.e:.6f})")

    print("\n--- Birthday Problem ---")
    for n in [10, 23, 50, 70]:
        p = birthday_collision_probability(n)
        print(f"  n={n:3d}: P(collision) = {p:.4f}")
    threshold_50 = birthday_group_size_for_probability(0.50)
    print(f"  Group size for P >= 0.50: {threshold_50}")

    print("\n--- Classic Problems ---")
    analytic = expected_flips_two_heads_in_row()
    simulated = simulate_flips_two_heads_in_row()
    print(f"E[flips until HH]: analytic={analytic:.2f}, simulated~={simulated:.2f}")

    analytic_ace = ace_before_king_probability()
    simulated_ace = simulate_ace_before_king()
    print(f"P(ace before king): analytic={analytic_ace:.4f}, simulated~={simulated_ace:.4f}")

    print()
    distribution_summary()
