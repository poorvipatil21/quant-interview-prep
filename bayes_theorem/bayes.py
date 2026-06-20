"""
Bayes Theorem — discrete updates, Monty Hall, and the medical test paradox.
"""

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Core Bayes update
# ---------------------------------------------------------------------------

def bayes_update(
    prior: float,
    likelihood_given_h: float,
    likelihood_given_not_h: float,
) -> float:
    """
    Single binary-hypothesis Bayes update.

    Returns P(H|E) given:
      prior                  = P(H)
      likelihood_given_h     = P(E|H)
      likelihood_given_not_h = P(E|¬H)
    """
    p_h = prior
    p_not_h = 1 - prior
    p_e = likelihood_given_h * p_h + likelihood_given_not_h * p_not_h
    return (likelihood_given_h * p_h) / p_e


def bayes_update_multi(
    priors: list[float],
    likelihoods: list[float],
) -> list[float]:
    """
    General Bayes update over multiple mutually exclusive hypotheses.

    Returns posterior P(H_i|E) for each hypothesis.
    """
    unnorm = [l * p for l, p in zip(likelihoods, priors)]
    total = sum(unnorm)
    return [u / total for u in unnorm]


def sequential_bayes_update(
    prior: float,
    observations: list[tuple[float, float]],
) -> list[float]:
    """
    Update a binary hypothesis sequentially given a stream of evidence.

    observations: list of (P(E|H), P(E|¬H)) tuples.
    Returns list of posteriors after each observation.
    """
    posteriors = []
    p = prior
    for lik_h, lik_not_h in observations:
        p = bayes_update(p, lik_h, lik_not_h)
        posteriors.append(p)
    return posteriors


# ---------------------------------------------------------------------------
# Medical test paradox
# ---------------------------------------------------------------------------

def medical_test(
    prevalence: float,
    sensitivity: float,
    specificity: float,
) -> dict:
    """
    Classic base-rate neglect problem.

    sensitivity = P(positive | disease)   = true positive rate
    specificity = P(negative | no disease) = true negative rate

    Returns:
      ppv: P(disease | positive)  — positive predictive value
      npv: P(no disease | negative) — negative predictive value
    """
    p_disease = prevalence
    p_no_disease = 1 - prevalence
    false_positive_rate = 1 - specificity

    p_pos_given_disease    = sensitivity
    p_pos_given_no_disease = false_positive_rate

    p_positive = p_pos_given_disease * p_disease + p_pos_given_no_disease * p_no_disease
    ppv = (p_pos_given_disease * p_disease) / p_positive

    p_neg_given_disease    = 1 - sensitivity
    p_neg_given_no_disease = specificity
    p_negative = p_neg_given_disease * p_disease + p_neg_given_no_disease * p_no_disease
    npv = (p_neg_given_no_disease * p_no_disease) / p_negative

    return {
        "ppv": ppv,
        "npv": npv,
        "p_positive": p_positive,
        "p_negative": p_negative,
    }


# ---------------------------------------------------------------------------
# Monty Hall problem
# ---------------------------------------------------------------------------

def monty_hall_analytic() -> dict:
    """
    Analytic solution to the Monty Hall problem.

    Stay strategy:   P(win) = 1/3
    Switch strategy: P(win) = 2/3

    Bayes argument:
      After host opens a losing door, P(car behind your door | host opens door k)
      can be computed via Bayes — it remains 1/3.
    """
    p_win_stay   = 1 / 3
    p_win_switch = 2 / 3
    return {"p_win_stay": p_win_stay, "p_win_switch": p_win_switch}


def simulate_monty_hall(n_trials: int = 300_000, rng_seed: int = 1) -> dict:
    """Monte Carlo verification of Monty Hall."""
    rng = np.random.default_rng(rng_seed)
    n_doors = 3
    car   = rng.integers(0, n_doors, size=n_trials)
    pick  = rng.integers(0, n_doors, size=n_trials)

    wins_stay = np.sum(pick == car)

    # Simulate switching: host reveals a losing door, contestant switches
    wins_switch = 0
    for i in range(n_trials):
        available = [d for d in range(n_doors) if d != pick[i] and d != car[i]]
        # host reveals one of the available losing doors (random if tie)
        remaining = [d for d in range(n_doors) if d != pick[i] and d != available[0]]
        # contestant switches to the other remaining door
        new_pick = remaining[0]
        if new_pick == car[i]:
            wins_switch += 1

    return {
        "p_win_stay_simulated":   wins_stay   / n_trials,
        "p_win_switch_simulated": wins_switch / n_trials,
    }


# ---------------------------------------------------------------------------
# Bayesian coin bias estimation
# ---------------------------------------------------------------------------

def beta_posterior(
    n_heads: int,
    n_tails: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> dict:
    """
    Beta-Binomial conjugate model for estimating coin bias θ.

    Prior:     θ ~ Beta(alpha, beta)   (uniform prior = Beta(1,1))
    Posterior: θ | data ~ Beta(alpha + heads, beta + tails)

    Returns posterior mean, mode, and 95% credible interval.
    """
    post_alpha = prior_alpha + n_heads
    post_beta  = prior_beta  + n_tails
    dist = stats.beta(post_alpha, post_beta)
    mode = (post_alpha - 1) / (post_alpha + post_beta - 2) if post_alpha > 1 else 0.0
    return {
        "posterior_alpha": post_alpha,
        "posterior_beta":  post_beta,
        "posterior_mean":  dist.mean(),
        "posterior_mode":  mode,
        "credible_interval_95": dist.interval(0.95),
    }


# ---------------------------------------------------------------------------
# Naive Bayes classifier (text-style)
# ---------------------------------------------------------------------------

def naive_bayes_classify(
    class_priors: list[float],
    feature_likelihoods: list[list[float]],
) -> list[float]:
    """
    Returns the posterior probability for each class.

    class_priors:        P(C_k) for each class k
    feature_likelihoods: P(f_i | C_k) for each class k and feature i
                         shape: [n_classes][n_features]
    """
    log_unnorm = []
    for k, prior in enumerate(class_priors):
        log_p = np.log(prior) + sum(np.log(p) for p in feature_likelihoods[k])
        log_unnorm.append(log_p)
    log_unnorm = np.array(log_unnorm)
    log_unnorm -= log_unnorm.max()  # numeric stability
    unnorm = np.exp(log_unnorm)
    return (unnorm / unnorm.sum()).tolist()


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("BAYES THEOREM")
    print("=" * 55)

    print("\n--- Medical Test (base-rate neglect) ---")
    result = medical_test(prevalence=0.01, sensitivity=0.99, specificity=0.95)
    print("Disease prevalence = 1%, sensitivity = 99%, specificity = 95%")
    print(f"  P(disease | positive test) = {result['ppv']:.4f}  <-- only {result['ppv']*100:.1f}%!")
    print(f"  P(no disease | negative test) = {result['npv']:.6f}")

    print("\n--- Monty Hall Problem ---")
    analytic = monty_hall_analytic()
    print(f"Analytic:  stay={analytic['p_win_stay']:.4f}, switch={analytic['p_win_switch']:.4f}")
    sim = simulate_monty_hall()
    print(f"Simulated: stay={sim['p_win_stay_simulated']:.4f}, switch={sim['p_win_switch_simulated']:.4f}")

    print("\n--- Coin Bias (Beta-Binomial posterior) ---")
    print("Observed 7 heads in 10 flips (uniform prior):")
    post = beta_posterior(n_heads=7, n_tails=3)
    print(f"  Posterior mean:  {post['posterior_mean']:.4f}")
    print(f"  Posterior mode:  {post['posterior_mode']:.4f}")
    print(f"  95% credible interval: ({post['credible_interval_95'][0]:.4f}, {post['credible_interval_95'][1]:.4f})")

    print("\n--- Sequential Bayesian Updates ---")
    print("Prior P(biased coin) = 0.5")
    print("Biased coin: P(H)=0.9; Fair coin: P(H)=0.5")
    observations = [(0.9, 0.5)] * 5  # 5 heads in a row
    posteriors = sequential_bayes_update(0.5, observations)
    for i, p in enumerate(posteriors, 1):
        print(f"  After {i} head(s): P(biased | data) = {p:.4f}")

    print("\n--- Naive Bayes Classifier Demo ---")
    # Two classes: spam / not-spam; two features: P(word1|class), P(word2|class)
    class_priors = [0.3, 0.7]          # P(spam)=0.3, P(ham)=0.7
    feature_likelihoods = [
        [0.8, 0.6],   # spam: P(word1|spam)=0.8, P(word2|spam)=0.6
        [0.1, 0.3],   # ham:  P(word1|ham)=0.1,  P(word2|ham)=0.3
    ]
    posteriors = naive_bayes_classify(class_priors, feature_likelihoods)
    print(f"P(spam | features):  {posteriors[0]:.4f}")
    print(f"P(ham  | features):  {posteriors[1]:.4f}")
