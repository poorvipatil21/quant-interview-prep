"""
Expected Value — calculations, Kelly criterion, and classic interview problems.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Core EV helpers
# ---------------------------------------------------------------------------

def expected_value(outcomes: list[float], probabilities: list[float]) -> float:
    """E[X] = Σ x_i * P(x_i)."""
    if abs(sum(probabilities) - 1.0) > 1e-9:
        raise ValueError("Probabilities must sum to 1")
    return sum(x * p for x, p in zip(outcomes, probabilities))


def variance(outcomes: list[float], probabilities: list[float]) -> float:
    """Var[X] = E[X²] - (E[X])²."""
    ev = expected_value(outcomes, probabilities)
    ev_sq = expected_value([x**2 for x in outcomes], probabilities)
    return ev_sq - ev**2


def conditional_ev(joint: list[tuple[float, float]]) -> float:
    """
    E[X|event] using joint probabilities P(X=x, event).
    joint: list of (x_value, P(X=x, event))
    """
    total_prob = sum(p for _, p in joint)
    if total_prob == 0:
        raise ValueError("Event has zero probability")
    return sum(x * p for x, p in joint) / total_prob


# ---------------------------------------------------------------------------
# Die roll — optimal one-reroll strategy
# ---------------------------------------------------------------------------

def die_reroll_ev(n_faces: int = 6) -> dict:
    """
    Roll an n-sided die; optionally reroll once to maximise score.
    Optimal: reroll iff current value < E[single roll].

    Returns the threshold, EV with optimal play, and EV of a single roll.
    """
    ev_single = (n_faces + 1) / 2
    # Keep if x >= ev_single, else reroll for ev_single
    threshold = math.ceil(ev_single)
    faces = list(range(1, n_faces + 1))
    p = 1 / n_faces
    ev_optimal = sum(max(x, ev_single) * p for x in faces)
    return {
        "ev_single_roll": ev_single,
        "reroll_threshold": threshold,
        "ev_optimal_play": ev_optimal,
    }


def simulate_die_reroll(n_faces: int = 6, n_trials: int = 500_000, rng_seed: int = 7) -> float:
    """Monte Carlo check of the optimal die-reroll strategy."""
    rng = np.random.default_rng(rng_seed)
    threshold = math.ceil((n_faces + 1) / 2)
    rolls = rng.integers(1, n_faces + 1, size=(n_trials, 2))
    first = rolls[:, 0]
    second = rolls[:, 1]
    scores = np.where(first >= threshold, first, second)
    return scores.mean()


# ---------------------------------------------------------------------------
# Kelly criterion
# ---------------------------------------------------------------------------

def kelly_fraction(win_prob: float, win_payout: float, loss_amount: float = 1.0) -> float:
    """
    Optimal fraction of bankroll to bet to maximise log-wealth growth.

    Kelly formula (general):  f* = (b*p - q) / b
    where b = win_payout per unit risked, p = win_prob, q = 1-p.
    """
    p = win_prob
    q = 1 - p
    b = win_payout / loss_amount
    return (b * p - q) / b


def simulate_kelly_growth(
    win_prob: float,
    win_payout: float,
    n_bets: int = 500,
    n_paths: int = 1_000,
    fraction_multiplier: float = 1.0,
    rng_seed: int = 0,
) -> np.ndarray:
    """
    Simulate bankroll growth over n_bets for fraction_multiplier * Kelly.
    Returns array of final bankrolls (shape: n_paths).
    """
    rng = np.random.default_rng(rng_seed)
    f_kelly = kelly_fraction(win_prob, win_payout)
    f = f_kelly * fraction_multiplier
    bankroll = np.ones(n_paths)
    wins = rng.random((n_bets, n_paths)) < win_prob
    for bet_wins in wins:
        bankroll[bet_wins] *= 1 + f * win_payout
        bankroll[~bet_wins] *= 1 - f
    return bankroll


# ---------------------------------------------------------------------------
# St. Petersburg paradox
# ---------------------------------------------------------------------------

def st_petersburg_ev(max_flips: int = 30) -> float:
    """
    Finite approximation of the St. Petersburg game EV.
    Pays 2^n where n = flips until first tail.
    True EV is infinite; this caps at max_flips rounds.
    """
    ev = 0.0
    for n in range(1, max_flips + 1):
        p_n = (0.5) ** n      # probability that first tail is on flip n
        payout = 2 ** n
        ev += p_n * payout
    return ev


# ---------------------------------------------------------------------------
# Law of total expectation demo
# ---------------------------------------------------------------------------

def total_expectation_demo():
    """
    E[revenue] of a product sold to two segments A and B.
    P(customer is A) = 0.4, E[spend|A] = 120.
    P(customer is B) = 0.6, E[spend|B] = 80.
    E[spend] = 0.4*120 + 0.6*80 = 96.
    """
    p_a, ev_given_a = 0.4, 120.0
    p_b, ev_given_b = 0.6,  80.0
    ev_total = p_a * ev_given_a + p_b * ev_given_b
    return ev_total


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("EXPECTED VALUE")
    print("=" * 55)

    print("\n--- Basic EV & Variance ---")
    outcomes    = [-1, 0, 1, 2, 5]
    probs       = [0.1, 0.2, 0.3, 0.3, 0.1]
    ev  = expected_value(outcomes, probs)
    var = variance(outcomes, probs)
    print(f"Outcomes:      {outcomes}")
    print(f"Probabilities: {probs}")
    print(f"E[X]   = {ev:.4f}")
    print(f"Var[X] = {var:.4f}   SD = {var**0.5:.4f}")

    print("\n--- Die Reroll Problem (6-sided) ---")
    result = die_reroll_ev(6)
    print(f"EV single roll:     {result['ev_single_roll']:.4f}")
    print(f"Reroll threshold:   {result['reroll_threshold']}")
    print(f"EV with optimal play: {result['ev_optimal_play']:.4f}")
    sim_ev = simulate_die_reroll()
    print(f"Simulated EV:       {sim_ev:.4f}")

    print("\n--- Kelly Criterion ---")
    p_win, win_pay = 0.55, 1.0
    f = kelly_fraction(p_win, win_pay)
    print(f"Win prob={p_win}, payout={win_pay}x")
    print(f"Kelly fraction = {f:.4f}  ({f*100:.1f}% of bankroll per bet)")

    print("\nBankroll after 500 bets (1000 paths), median:")
    for mult, label in [(0.5, "Half Kelly"), (1.0, "Full Kelly"), (2.0, "Double Kelly")]:
        final = simulate_kelly_growth(p_win, win_pay, fraction_multiplier=mult)
        print(f"  {label:13s}: median={np.median(final):.2f}, mean={final.mean():.2f}")

    print("\n--- St. Petersburg Paradox ---")
    for cap in [10, 20, 30, 50]:
        ev_sp = st_petersburg_ev(cap)
        print(f"  Cap at {cap:2d} flips: EV ~= ${ev_sp:.2f}")

    print("\n--- Law of Total Expectation ---")
    ev_rev = total_expectation_demo()
    print(f"E[customer spend] = ${ev_rev:.2f}")
