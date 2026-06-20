"""
Monte Carlo Simulations — pi estimation, option pricing, VaR, and convergence.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# π estimation
# ---------------------------------------------------------------------------

def estimate_pi(n_samples: int, rng_seed: int = 42) -> float:
    """
    Estimate π by sampling uniform points in [−1,1]² and checking
    if they fall inside the unit circle.
    """
    rng = np.random.default_rng(rng_seed)
    x, y = rng.uniform(-1, 1, (2, n_samples))
    inside = (x**2 + y**2) <= 1.0
    return 4 * inside.mean()


def pi_convergence(sample_sizes: list[int], rng_seed: int = 0) -> list[float]:
    """Return π estimates at each sample size to show convergence."""
    return [estimate_pi(n, rng_seed) for n in sample_sizes]


# ---------------------------------------------------------------------------
# European option pricing (Black-Scholes Monte Carlo)
# ---------------------------------------------------------------------------

def european_call_mc(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int = 500_000,
    rng_seed: int = 1,
) -> dict:
    """
    Price a European call option via Monte Carlo under risk-neutral measure.

    S_T = S0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z),  Z ~ N(0,1)
    Price = e^{-rT} * E[max(S_T - K, 0)]
    """
    rng = np.random.default_rng(rng_seed)
    Z = rng.standard_normal(n_paths)
    S_T = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0.0)
    discount = np.exp(-r * T)
    price = discount * payoffs.mean()
    se = discount * payoffs.std() / np.sqrt(n_paths)
    return {
        "price": price,
        "standard_error": se,
        "confidence_interval_95": (price - 1.96 * se, price + 1.96 * se),
    }


def european_call_black_scholes(
    S0: float, K: float, r: float, sigma: float, T: float
) -> float:
    """Closed-form Black-Scholes price for a European call (for validation)."""
    from scipy.stats import norm
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ---------------------------------------------------------------------------
# Asian option pricing (path-dependent — no closed form)
# ---------------------------------------------------------------------------

def asian_call_mc(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 252,
    n_paths: int = 200_000,
    rng_seed: int = 2,
) -> dict:
    """
    Price an arithmetic-average Asian call option via Monte Carlo.
    Payoff = max(avg(S) - K, 0)
    """
    rng = np.random.default_rng(rng_seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_prices = np.log(S0) + np.cumsum(increments, axis=1)
    prices = np.exp(log_prices)
    avg_price = prices.mean(axis=1)
    payoffs = np.maximum(avg_price - K, 0.0)
    discount = np.exp(-r * T)
    price = discount * payoffs.mean()
    se = discount * payoffs.std() / np.sqrt(n_paths)
    return {
        "price": price,
        "standard_error": se,
        "confidence_interval_95": (price - 1.96 * se, price + 1.96 * se),
    }


# ---------------------------------------------------------------------------
# Value at Risk (VaR) and Expected Shortfall (CVaR)
# ---------------------------------------------------------------------------

def portfolio_var(
    portfolio_return_mean: float,
    portfolio_return_std: float,
    confidence: float = 0.95,
    horizon_days: int = 1,
    portfolio_value: float = 1_000_000,
    n_paths: int = 500_000,
    rng_seed: int = 3,
) -> dict:
    """
    Monte Carlo VaR and CVaR for a single-asset normal portfolio.

    Args:
        portfolio_return_mean: annualised mean daily return
        portfolio_return_std:  annualised daily return volatility
        confidence:            e.g. 0.95 for 95% VaR
    """
    rng = np.random.default_rng(rng_seed)
    daily_returns = rng.normal(
        portfolio_return_mean / 252,
        portfolio_return_std / np.sqrt(252),
        (n_paths, horizon_days),
    )
    pnl = portfolio_value * (np.exp(daily_returns.sum(axis=1)) - 1)
    var = -np.percentile(pnl, (1 - confidence) * 100)
    cvar = -pnl[pnl <= -var].mean()
    return {
        "VaR": var,
        "CVaR_expected_shortfall": cvar,
        "confidence": confidence,
        "horizon_days": horizon_days,
    }


# ---------------------------------------------------------------------------
# Antithetic variates — variance reduction example
# ---------------------------------------------------------------------------

def estimate_pi_antithetic(n_samples: int, rng_seed: int = 42) -> float:
    """
    Estimate π using antithetic variates.
    For each point (x, y) also evaluate its antithetic counterpart (-x, -y).
    Both lie in the same unit circle, so the indicator is the same —
    but the approach illustrates the pairing principle.
    Instead we demonstrate it on a smooth integrand: E[sin(U)] for U ~ Uniform[0,π].
    True value = 2/π.
    """
    rng = np.random.default_rng(rng_seed)
    u = rng.uniform(0, np.pi, n_samples)
    u_anti = np.pi - u
    paired_mean = (np.sin(u) + np.sin(u_anti)) / 2
    integral_estimate = paired_mean.mean()  # ≈ 2/π
    return integral_estimate


# ---------------------------------------------------------------------------
# Convergence analysis
# ---------------------------------------------------------------------------

def convergence_analysis(
    true_value: float,
    sample_sizes: list[int],
    estimator_fn,
    rng_seed: int = 99,
) -> dict:
    """
    Run an estimator at increasing sample sizes and record absolute errors.
    Useful for demonstrating the O(1/√n) convergence of Monte Carlo.
    """
    errors = []
    estimates = []
    for n in sample_sizes:
        est = estimator_fn(n, rng_seed)
        estimates.append(est)
        errors.append(abs(est - true_value))
    return {"sample_sizes": sample_sizes, "estimates": estimates, "abs_errors": errors}


def plot_convergence(conv: dict, title: str = "MC Convergence", save_path: str = None):
    """Plot absolute error vs sample size on a log-log scale."""
    ns = conv["sample_sizes"]
    errs = conv["abs_errors"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(ns, errs, "o-", label="MC error")
    ref_n = np.array(ns, dtype=float)
    ax.loglog(ref_n, errs[0] * np.sqrt(ns[0] / ref_n), "--", label="O(1/sqrt(n)) reference")
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("Absolute error")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    return fig


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("MONTE CARLO SIMULATIONS")
    print("=" * 55)

    # --- π estimation ---
    print("\n--- pi Estimation ---")
    for n in [1_000, 10_000, 100_000, 1_000_000]:
        pi_est = estimate_pi(n)
        print(f"  n={n:>9,}: pi ~= {pi_est:.6f}  (error {abs(pi_est - np.pi):.2e})")

    # --- European call option ---
    print("\n--- European Call Option (Black-Scholes Monte Carlo) ---")
    params = dict(S0=100, K=105, r=0.05, sigma=0.2, T=1.0)
    mc_result = european_call_mc(**params, n_paths=500_000)
    bs_price   = european_call_black_scholes(**params)
    print(f"  Black-Scholes price: ${bs_price:.4f}")
    print(f"  MC price:            ${mc_result['price']:.4f}  +/- {mc_result['standard_error']:.4f}")
    ci = mc_result["confidence_interval_95"]
    print(f"  95% CI:              (${ci[0]:.4f}, ${ci[1]:.4f})")

    # --- Asian call option ---
    print("\n--- Asian Call Option (path-dependent) ---")
    asian = asian_call_mc(**params, n_paths=200_000)
    print(f"  Asian call price: ${asian['price']:.4f}  +/- {asian['standard_error']:.4f}")
    print(f"  (Lower than European - averaging reduces volatility)")

    # --- VaR ---
    print("\n--- Portfolio Value at Risk (1M portfolio) ---")
    var_result = portfolio_var(
        portfolio_return_mean=0.08,
        portfolio_return_std=0.18,
        confidence=0.95,
    )
    print(f"  95% 1-day VaR: ${var_result['VaR']:,.0f}")
    print(f"  95% 1-day CVaR (Expected Shortfall): ${var_result['CVaR_expected_shortfall']:,.0f}")

    # --- Convergence ---
    print("\n--- Convergence Analysis ---")
    sizes = [100, 500, 1_000, 5_000, 10_000, 100_000]
    conv = convergence_analysis(np.pi, sizes, estimate_pi)
    for n, err in zip(conv["sample_sizes"], conv["abs_errors"]):
        print(f"  n={n:>7,}: |error| = {err:.4f}")

    # Save convergence plot
    fig = plot_convergence(conv, "pi Estimation Convergence", save_path="monte_carlo/convergence.png")
    print("\n  Convergence plot saved to monte_carlo/convergence.png")
    plt.close(fig)
