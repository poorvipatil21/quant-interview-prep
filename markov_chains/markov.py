"""
Markov Chains — transition matrices, steady states, absorbing chains, random walks.
"""

import numpy as np
from scipy import linalg


# ---------------------------------------------------------------------------
# Transition matrix utilities
# ---------------------------------------------------------------------------

def validate_transition_matrix(P: np.ndarray) -> None:
    """Raise ValueError if P is not a valid stochastic matrix."""
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Transition matrix must be square")
    if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Each row must sum to 1")
    if np.any(P < 0):
        raise ValueError("All entries must be non-negative")


def n_step_transition(P: np.ndarray, n: int) -> np.ndarray:
    """Return the n-step transition matrix P^n."""
    validate_transition_matrix(P)
    return np.linalg.matrix_power(P, n)


def steady_state(P: np.ndarray) -> np.ndarray:
    """
    Compute the stationary distribution π such that π P = π, Σπ_i = 1.

    Solves the left eigenvector problem: find the eigenvector of P^T
    corresponding to eigenvalue 1.
    """
    validate_transition_matrix(P)
    n = P.shape[0]
    # Solve (P^T - I) π = 0 subject to Σπ = 1
    A = (P.T - np.eye(n))
    A = np.vstack([A, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.abs(pi)
    return pi / pi.sum()


def simulate_chain(
    P: np.ndarray,
    start_state: int,
    n_steps: int,
    rng_seed: int = 0,
) -> np.ndarray:
    """Simulate a single Markov chain trajectory."""
    validate_transition_matrix(P)
    rng = np.random.default_rng(rng_seed)
    n_states = P.shape[0]
    trajectory = np.empty(n_steps + 1, dtype=int)
    trajectory[0] = start_state
    for t in range(n_steps):
        trajectory[t + 1] = rng.choice(n_states, p=P[trajectory[t]])
    return trajectory


def empirical_steady_state(
    P: np.ndarray,
    start_state: int = 0,
    n_steps: int = 500_000,
    rng_seed: int = 42,
) -> np.ndarray:
    """Estimate steady-state by running a long chain and computing visit frequencies."""
    traj = simulate_chain(P, start_state, n_steps, rng_seed)
    n_states = P.shape[0]
    counts = np.bincount(traj, minlength=n_states)
    return counts / counts.sum()


# ---------------------------------------------------------------------------
# Absorbing Markov chains
# ---------------------------------------------------------------------------

def absorbing_chain_analysis(P: np.ndarray, absorbing_states: list[int]) -> dict:
    """
    Fundamental matrix analysis for an absorbing Markov chain.

    Returns:
      N:  fundamental matrix — N[i,j] = expected visits to transient state j
          starting from transient state i (before absorption)
      t:  expected steps to absorption from each transient state
      B:  absorption probabilities — B[i,j] = P(absorbed into state j | start i)
    """
    validate_transition_matrix(P)
    n = P.shape[0]
    transient = [i for i in range(n) if i not in absorbing_states]

    Q = P[np.ix_(transient, transient)]          # transient → transient
    R = P[np.ix_(transient, absorbing_states)]   # transient → absorbing

    N = np.linalg.inv(np.eye(len(transient)) - Q)  # fundamental matrix
    t = N.sum(axis=1)                               # expected steps to absorption
    B = N @ R                                       # absorption probabilities

    return {
        "fundamental_matrix": N,
        "expected_steps_to_absorption": t,
        "absorption_probabilities": B,
        "transient_states": transient,
        "absorbing_states": absorbing_states,
    }


# ---------------------------------------------------------------------------
# Random walk on a line (gambler's ruin)
# ---------------------------------------------------------------------------

def gamblers_ruin_probability(wealth: int, target: int, p_win: float = 0.5) -> float:
    """
    P(gambler reaches `target` before ruin | starts at `wealth`).

    Fair game (p=0.5): P = wealth / target
    Biased (p ≠ 0.5):  P = (1 - (q/p)^wealth) / (1 - (q/p)^target)
    """
    q = 1 - p_win
    if abs(p_win - 0.5) < 1e-12:
        return wealth / target
    r = q / p_win
    return (1 - r**wealth) / (1 - r**target)


def gamblers_ruin_expected_duration(wealth: int, target: int, p_win: float = 0.5) -> float:
    """
    Expected number of steps until the game ends (ruin or target reached).
    Fair game: E[T] = wealth * (target - wealth).
    """
    q = 1 - p_win
    if abs(p_win - 0.5) < 1e-12:
        return wealth * (target - wealth)
    p_reach_target = gamblers_ruin_probability(wealth, target, p_win)
    # General formula derived from optional stopping theorem
    ev = (wealth - target * p_reach_target) / (q - p_win)
    return ev


def simulate_gamblers_ruin(
    wealth: int,
    target: int,
    p_win: float = 0.5,
    n_trials: int = 100_000,
    rng_seed: int = 5,
) -> dict:
    """Monte Carlo gambler's ruin simulation."""
    rng = np.random.default_rng(rng_seed)
    successes = 0
    total_steps = 0
    for _ in range(n_trials):
        w = wealth
        steps = 0
        while 0 < w < target:
            w += 1 if rng.random() < p_win else -1
            steps += 1
        if w == target:
            successes += 1
        total_steps += steps
    return {
        "p_ruin_simulated": 1 - successes / n_trials,
        "p_reach_target_simulated": successes / n_trials,
        "expected_duration_simulated": total_steps / n_trials,
    }


# ---------------------------------------------------------------------------
# Mixing time analysis
# ---------------------------------------------------------------------------

def mixing_time_analysis(P: np.ndarray, epsilon: float = 0.01) -> dict:
    """
    Estimate mixing time: smallest t such that ||P^t[i,:] - π||_TV < epsilon
    for all starting states i.

    Uses total variation distance: ||μ - ν||_TV = 0.5 * Σ|μ_i - ν_i|.
    """
    pi = steady_state(P)
    t = 0
    Pt = np.eye(P.shape[0])
    while True:
        Pt = Pt @ P
        t += 1
        max_tv = max(0.5 * np.abs(Pt[i] - pi).sum() for i in range(P.shape[0]))
        if max_tv < epsilon:
            return {"mixing_time": t, "final_tv_distance": max_tv}
        if t > 10_000:
            return {"mixing_time": None, "final_tv_distance": max_tv}


# ---------------------------------------------------------------------------
# Example chains
# ---------------------------------------------------------------------------

def weather_chain() -> np.ndarray:
    """
    Simple 3-state weather Markov chain.
    States: 0=Sunny, 1=Cloudy, 2=Rainy
    """
    return np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.4, 0.3],
        [0.2, 0.3, 0.5],
    ])


def market_regime_chain() -> np.ndarray:
    """
    3-state market regime chain.
    States: 0=Bull, 1=Neutral, 2=Bear
    """
    return np.array([
        [0.9, 0.07, 0.03],
        [0.15, 0.70, 0.15],
        [0.05, 0.15, 0.80],
    ])


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("MARKOV CHAINS")
    print("=" * 55)

    # --- Weather chain ---
    P_weather = weather_chain()
    pi_weather = steady_state(P_weather)
    print("\n--- Weather Markov Chain ---")
    print("Transition matrix:")
    print(P_weather)
    print(f"\nSteady-state: Sunny={pi_weather[0]:.4f}, Cloudy={pi_weather[1]:.4f}, Rainy={pi_weather[2]:.4f}")

    emp = empirical_steady_state(P_weather, n_steps=1_000_000)
    print(f"Empirical:    Sunny={emp[0]:.4f}, Cloudy={emp[1]:.4f}, Rainy={emp[2]:.4f}")

    mt = mixing_time_analysis(P_weather)
    print(f"Mixing time (e=0.01): {mt['mixing_time']} steps")

    # --- Market regime chain ---
    P_market = market_regime_chain()
    pi_market = steady_state(P_market)
    print("\n--- Market Regime Chain ---")
    print(f"Steady-state: Bull={pi_market[0]:.4f}, Neutral={pi_market[1]:.4f}, Bear={pi_market[2]:.4f}")

    print("\n10-step transition from Bull market:")
    P10 = n_step_transition(P_market, 10)
    labels = ["Bull", "Neutral", "Bear"]
    for j, label in enumerate(labels):
        print(f"  P(state={label} after 10 steps | start=Bull) = {P10[0, j]:.4f}")

    # --- Absorbing chain (gambler's ruin as Markov chain) ---
    print("\n--- Gambler's Ruin (analytic vs. simulation) ---")
    wealth, target = 3, 6
    p_reach_analytic   = gamblers_ruin_probability(wealth, target, p_win=0.5)
    expected_dur       = gamblers_ruin_expected_duration(wealth, target, p_win=0.5)
    sim_result         = simulate_gamblers_ruin(wealth, target, p_win=0.5)
    print(f"Start: {wealth}, Target: {target}, Fair coin")
    print(f"  P(reach target) analytic:  {p_reach_analytic:.4f}")
    print(f"  P(reach target) simulated: {sim_result['p_reach_target_simulated']:.4f}")
    print(f"  E[steps] analytic:         {expected_dur:.2f}")
    print(f"  E[steps] simulated:        {sim_result['expected_duration_simulated']:.2f}")

    # Biased coin
    p_biased = 0.45
    p_reach_biased = gamblers_ruin_probability(wealth, target, p_win=p_biased)
    print(f"\nWith p_win={p_biased} (unfair):")
    print(f"  P(reach target) = {p_reach_biased:.4f}  (fair was {p_reach_analytic:.4f})")

    # --- Absorbing chain fundamental matrix ---
    print("\n--- Absorbing Chain: Fundamental Matrix ---")
    # 4-state chain: states 0,1,2 transient; state 3 absorbing (ruin at 0 too)
    # Gambler with wealth in {1,2}, target=3, ruin=0
    # Build full 4-state transition matrix for wealth={0,1,2,3}
    p = 0.5
    P_abs = np.array([
        [1.0, 0.0, 0.0, 0.0],   # state 0: absorbing (ruin)
        [0.5, 0.0, 0.5, 0.0],   # state 1: go to 0 or 2
        [0.0, 0.5, 0.0, 0.5],   # state 2: go to 1 or 3
        [0.0, 0.0, 0.0, 1.0],   # state 3: absorbing (win)
    ])
    result = absorbing_chain_analysis(P_abs, absorbing_states=[0, 3])
    print(f"Transient states: {result['transient_states']}")
    print(f"Expected steps to absorption from state 1: {result['expected_steps_to_absorption'][0]:.2f}")
    print(f"Expected steps to absorption from state 2: {result['expected_steps_to_absorption'][1]:.2f}")
    print("Absorption probabilities (rows=start state, cols=[ruin, win]):")
    print(result["absorption_probabilities"].round(4))
